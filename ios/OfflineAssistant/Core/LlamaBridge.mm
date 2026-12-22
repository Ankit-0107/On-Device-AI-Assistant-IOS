#import "LlamaBridge.h"
#import <llama/llama.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

static constexpr int   kDefaultContextSize = 2048;
static constexpr int   kOverflowHeadroom   = 4;
static constexpr int   kBatchSize          = 512;
static constexpr int   kThreadsMin         = 2;
static constexpr int   kThreadsMax         = 4;
static constexpr float kDefaultTemp        = 0.3f;
static constexpr const char *kQwen3EmptyThink = "<think>\n\n</think>\n\n";

struct ChatEntry {
    std::string role;
    std::string content;
};

static inline void batch_clear(llama_batch &batch) {
    batch.n_tokens = 0;
}

static inline void batch_add(
        llama_batch &batch,
        llama_token token,
        llama_pos pos,
        llama_seq_id seq_id,
        bool want_logit) {
    const int i = batch.n_tokens;
    batch.token[i]        = token;
    batch.pos[i]          = pos;
    batch.n_seq_id[i]     = 1;
    batch.seq_id[i][0]    = seq_id;
    batch.logits[i]       = want_logit ? 1 : 0;
    batch.n_tokens++;
}

static bool is_valid_utf8(const char *str) {
    if (!str) return true;
    const auto *bytes = reinterpret_cast<const unsigned char *>(str);
    while (*bytes != 0x00) {
        int num = 0;
        if ((*bytes & 0x80) == 0x00)      num = 1;
        else if ((*bytes & 0xE0) == 0xC0) num = 2;
        else if ((*bytes & 0xF0) == 0xE0) num = 3;
        else if ((*bytes & 0xF8) == 0xF0) num = 4;
        else return false;
        bytes++;
        for (int i = 1; i < num; ++i) {
            if ((*bytes & 0xC0) != 0x80) return false;
            bytes++;
        }
    }
    return true;
}

static int optimal_cpu_threads() {
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    const int available = online > 0 ? static_cast<int>(online) : kThreadsMin;
    return std::max(kThreadsMin, std::min(kThreadsMax, available - 1));
}

static std::vector<llama_token> tokenize_text(
        const llama_vocab *vocab,
        const std::string &text,
        bool add_special,
        bool parse_special) {
    if (text.empty()) return {};
    int32_t capacity = static_cast<int32_t>(text.size()) + 16;
    std::vector<llama_token> tokens(capacity);
    int32_t count = llama_tokenize(
        vocab, text.c_str(), static_cast<int32_t>(text.size()),
        tokens.data(), capacity, add_special, parse_special);
    if (count < 0) {
        capacity = -count + 8;
        tokens.resize(capacity);
        count = llama_tokenize(
            vocab, text.c_str(), static_cast<int32_t>(text.size()),
            tokens.data(), capacity, add_special, parse_special);
    }
    if (count <= 0) return {};
    tokens.resize(static_cast<size_t>(count));
    return tokens;
}

static std::string token_to_piece_str(const llama_vocab *vocab, llama_token token) {
    char buf[128];
    int32_t n = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, true);
    if (n < 0) {
        std::string big(static_cast<size_t>(-n) + 1, '\0');
        n = llama_token_to_piece(vocab, token, big.data(), static_cast<int32_t>(big.size()), 0, true);
        if (n <= 0) return "";
        big.resize(static_cast<size_t>(n));
        return big;
    }
    return std::string(buf, static_cast<size_t>(n));
}

static std::string format_chat_fallback(const std::vector<ChatEntry> &msgs, bool add_assistant) {
    std::ostringstream ss;
    for (const auto &m : msgs) {
        ss << "<|im_start|>" << m.role << "\n" << m.content << "<|im_end|>\n";
    }
    if (add_assistant) {
        ss << "<|im_start|>assistant\n";
    }
    return ss.str();
}

static std::string format_single_delta(
        const llama_model *model,
        const std::vector<ChatEntry> &history,
        const ChatEntry &new_msg,
        bool add_assistant) {
    const char *tmpl = llama_model_chat_template(model, nullptr);

    std::vector<llama_chat_message> prev_c;
    prev_c.reserve(history.size());
    for (const auto &e : history) {
        prev_c.push_back({e.role.c_str(), e.content.c_str()});
    }

    std::vector<llama_chat_message> next_c = prev_c;
    next_c.push_back({new_msg.role.c_str(), new_msg.content.c_str()});

    auto apply = [&](const std::vector<llama_chat_message> &msgs, bool add_ass) -> std::string {
        if (!tmpl || std::strlen(tmpl) == 0) return "";
        std::vector<char> buf(4096);
        int32_t needed = llama_chat_apply_template(
            tmpl, msgs.data(), msgs.size(), add_ass, buf.data(), static_cast<int32_t>(buf.size()));
        if (needed < 0) return "";
        if (needed > static_cast<int32_t>(buf.size())) {
            buf.resize(static_cast<size_t>(needed) + 1);
            needed = llama_chat_apply_template(
                tmpl, msgs.data(), msgs.size(), add_ass, buf.data(), static_cast<int32_t>(buf.size()));
            if (needed <= 0) return "";
        }
        return std::string(buf.data(), static_cast<size_t>(needed));
    };

    const std::string prev_str = prev_c.empty() ? "" : apply(prev_c, false);
    const std::string next_str = apply(next_c, add_assistant);
    if (!next_str.empty() && next_str.rfind(prev_str, 0) == 0) {
        return next_str.substr(prev_str.size());
    }
    // Safe ChatML fallback matching Qwen2.5 / Qwen3 models
    return format_chat_fallback({new_msg}, add_assistant);
}

static NSError *make_llama_error(NSInteger code, NSString *message) {
    return [NSError errorWithDomain:@"OfflineAssistant.LlamaBridge"
                               code:code
                           userInfo:@{NSLocalizedDescriptionKey: message}];
}

@implementation LlamaBridge {
    llama_model *_model;
    llama_context *_context;
    llama_batch _batch;
    bool _batchInitialized;
    llama_sampler *_sampler;

    int _nCtx;
    int _nGpuLayersRequested;
    int _nGpuLayersActive;
    BOOL _useQ8Kv;
    BOOL _isQwen3;
    std::string _activeModelPath;
    uint64_t _activeModelSize;

    std::vector<ChatEntry> _chatMsgs;
    std::vector<llama_token> _systemTokens;
    size_t _systemMsgCount;
    llama_pos _systemPromptPos;
    llama_pos _currentPos;

    int _maxPredictTokens;
    int _generatedTokens;
    bool _assistantCommitted;
    std::string _cachedUtf8;
    std::ostringstream _assistantSs;
}

+ (void)initialize {
    if (self == [LlamaBridge class]) {
        llama_backend_init();
    }
}

- (instancetype)init {
    self = [super init];
    if (self) {
        _model = nullptr;
        _context = nullptr;
        _batch = {};
        _batchInitialized = false;
        _sampler = nullptr;
        _nCtx = kDefaultContextSize;
        _nGpuLayersRequested = 0;
        _nGpuLayersActive = 0;
        _useQ8Kv = NO;
        _isQwen3 = NO;
        _activeModelSize = 0;
        _systemMsgCount = 0;
        _systemPromptPos = 0;
        _currentPos = 0;
        _maxPredictTokens = 0;
        _generatedTokens = 0;
        _assistantCommitted = false;
    }
    return self;
}

- (void)dealloc {
    [self unload];
}

- (BOOL)isModelLoaded { return _model != nullptr && _context != nullptr; }
- (BOOL)isQwen3 { return _isQwen3; }
- (int)activeContextSize { return _nCtx; }
- (int)activeGpuLayers { return _nGpuLayersActive; }

- (void)resetShortTermStates {
    _maxPredictTokens = 0;
    _generatedTokens = 0;
    _assistantCommitted = false;
    _cachedUtf8.clear();
    _assistantSs.str("");
    _assistantSs.clear();
}

- (void)resetLongTermStatesClearingKv:(BOOL)clearKv {
    _chatMsgs.clear();
    _systemTokens.clear();
    _systemMsgCount = 0;
    _systemPromptPos = 0;
    _currentPos = 0;
    if (clearKv && _context != nullptr) {
        llama_memory_clear(llama_get_memory(_context), false);
    }
}

- (void)freeContextResources {
    [self resetLongTermStatesClearingKv:NO];
    [self resetShortTermStates];
    if (_sampler != nullptr) {
        llama_sampler_free(_sampler);
        _sampler = nullptr;
    }
    if (_batchInitialized) {
        llama_batch_free(_batch);
        _batch = {};
        _batchInitialized = false;
    }
    if (_context != nullptr) {
        llama_free(_context);
        _context = nullptr;
    }
}

- (void)unload {
    [self freeContextResources];
    if (_model != nullptr) {
        llama_model_free(_model);
        _model = nullptr;
    }
    _nGpuLayersRequested = 0;
    _nGpuLayersActive = 0;
    _isQwen3 = NO;
    _activeModelPath.clear();
    _activeModelSize = 0;
}

- (llama_context *)createContextWithModel:(llama_model *)model
                                     nCtx:(int)nCtx
                                  useQ8Kv:(BOOL)useQ8Kv {
    if (!model) return nullptr;
    const int safeCtx = std::max(256, nCtx);
    const int threads = optimal_cpu_threads();

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(safeCtx);
    cp.n_batch = static_cast<uint32_t>(std::min(kBatchSize, safeCtx));
    cp.n_ubatch = static_cast<uint32_t>(std::min(kBatchSize, safeCtx));
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.type_k = useQ8Kv ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    cp.type_v = useQ8Kv ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    if (useQ8Kv) {
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }

    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx && useQ8Kv) {
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        ctx = llama_init_from_model(model, cp);
    }
    return ctx;
}

- (BOOL)loadModelAtPath:(NSString *)modelPath
            contextSize:(int)contextSize
             nGpuLayers:(int)nGpuLayers
         useQuantizedKv:(BOOL)useQuantizedKv
                  error:(NSError **)error {
    [self unload];

    if (modelPath.length == 0 || ![[NSFileManager defaultManager] fileExistsAtPath:modelPath]) {
        if (error) *error = make_llama_error(1, @"Model file not found.");
        return NO;
    }

    const char *cPath = modelPath.UTF8String;
    int requestedLayers = std::max(0, nGpuLayers);
    int activeLayers = requestedLayers;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = requestedLayers;

    llama_model *model = llama_model_load_from_file(cPath, mp);
    if (!model && requestedLayers > 0) {
        // Automatic fallback to CPU if Metal allocation fails on device/simulator
        mp.n_gpu_layers = 0;
        activeLayers = 0;
        model = llama_model_load_from_file(cPath, mp);
    }
    if (!model) {
        if (error) *error = make_llama_error(2, @"Failed to load GGUF model.");
        return NO;
    }

    const int safeCtx = contextSize > 0 ? contextSize : kDefaultContextSize;
    llama_context *ctx = [self createContextWithModel:model nCtx:safeCtx useQ8Kv:useQuantizedKv];
    if (!ctx) {
        llama_model_free(model);
        if (error) *error = make_llama_error(3, @"Failed to initialize llama_context.");
        return NO;
    }

    _model = model;
    _context = ctx;
    _nCtx = static_cast<int>(llama_n_ctx(ctx));
    _nGpuLayersRequested = requestedLayers;
    _nGpuLayersActive = activeLayers;
    _useQ8Kv = useQuantizedKv;
    _batch = llama_batch_init(std::min(kBatchSize, _nCtx), 0, 1);
    _batchInitialized = true;
    _activeModelPath = cPath;
    NSDictionary *attrs = [[NSFileManager defaultManager] attributesOfItemAtPath:modelPath error:nil];
    _activeModelSize = [attrs fileSize];

    char arch[64] = {0};
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0) {
        _isQwen3 = (std::strcmp(arch, "qwen3") == 0 || std::strcmp(arch, "qwen35") == 0);
    }
    return YES;
}

- (BOOL)shiftContextIfPossible {
    if (!_context) return NO;
    const int nDiscard = (_currentPos - _systemPromptPos) / 2;
    if (nDiscard <= 0) return NO;
    llama_memory_t mem = llama_get_memory(_context);
    llama_memory_seq_rm(mem, 0, _systemPromptPos, _systemPromptPos + nDiscard);
    llama_memory_seq_add(mem, 0, _systemPromptPos + nDiscard, _currentPos, -nDiscard);
    _currentPos -= nDiscard;
    return YES;
}

- (BOOL)decodeTokens:(const std::vector<llama_token> &)tokens computeLastLogit:(BOOL)wantLast {
    if (!_context || !_batchInitialized) return NO;
    const int nCtx = static_cast<int>(llama_n_ctx(_context));
    const int maxUsable = nCtx - kOverflowHeadroom;
    const int maxBatch = std::min(kBatchSize, nCtx);

    for (size_t i = 0; i < tokens.size(); ) {
        int cur = std::min(static_cast<int>(tokens.size() - i), maxBatch);
        if (_currentPos + cur >= maxUsable) {
            if (![self shiftContextIfPossible]) return NO;
            const int avail = maxUsable - _currentPos;
            if (avail <= 0) return NO;
            cur = std::min(cur, avail);
        }
        batch_clear(_batch);
        for (int j = 0; j < cur; ++j) {
            const bool last = wantLast && (i + static_cast<size_t>(j) == tokens.size() - 1);
            batch_add(_batch, tokens[i + static_cast<size_t>(j)], _currentPos + j, 0, last);
        }
        if (llama_decode(_context, _batch) != 0) return NO;
        _currentPos += cur;
        i += static_cast<size_t>(cur);
    }
    return YES;
}

- (BOOL)setSystemPrompt:(NSString *)systemPrompt error:(NSError **)error {
    if (!_model || !_context || systemPrompt.length == 0) {
        if (error) *error = make_llama_error(10, @"Model not ready or system prompt empty.");
        return NO;
    }

    [self resetLongTermStatesClearingKv:YES];
    [self resetShortTermStates];

    ChatEntry sysEntry{"system", systemPrompt.UTF8String};
    const std::string formatted = format_single_delta(_model, _chatMsgs, sysEntry, false);
    _chatMsgs.push_back(sysEntry);

    auto tokens = tokenize_text(llama_model_get_vocab(_model), formatted, true, true);
    if (tokens.empty()) return YES;

    const int maxTokens = static_cast<int>(llama_n_ctx(_context)) - kOverflowHeadroom;
    if (static_cast<int>(tokens.size()) > maxTokens) {
        if (error) *error = make_llama_error(11, @"System prompt exceeds context size.");
        return NO;
    }
    if (![self decodeTokens:tokens computeLastLogit:NO]) {
        if (error) *error = make_llama_error(12, @"Failed to decode system prompt.");
        return NO;
    }

    _systemTokens = std::move(tokens);
    _systemMsgCount = _chatMsgs.size();
    _systemPromptPos = _currentPos;
    return YES;
}

- (NSString *)snapshotMetaKeyForHash:(NSString *)promptHash {
    NSString *name = [NSString stringWithUTF8String:_activeModelPath.c_str()].lastPathComponent;
    return [NSString stringWithFormat:@"v1|%llu|%d|%d|%@|%@",
            _activeModelSize, _nCtx, _useQ8Kv ? 1 : 0, promptHash, name ?: @""];
}

- (BOOL)saveSystemPromptSnapshotToPath:(NSString *)snapshotPath
                      systemPromptHash:(NSString *)systemPromptHash {
    if (!_context || snapshotPath.length == 0 || _systemTokens.empty()) return NO;
    const size_t bytes = llama_state_seq_save_file(
        _context, snapshotPath.UTF8String, 0, _systemTokens.data(), _systemTokens.size());
    if (bytes == 0) return NO;
    NSString *metaPath = [snapshotPath stringByAppendingString:@".meta"];
    [[self snapshotMetaKeyForHash:systemPromptHash] writeToFile:metaPath
                                                     atomically:YES
                                                       encoding:NSUTF8StringEncoding
                                                          error:nil];
    return YES;
}

- (BOOL)loadSystemPromptSnapshotFromPath:(NSString *)snapshotPath
                            systemPrompt:(NSString *)systemPrompt
                        systemPromptHash:(NSString *)systemPromptHash {
    if (!_context || snapshotPath.length == 0) return NO;
    NSString *metaPath = [snapshotPath stringByAppendingString:@".meta"];
    NSFileManager *fm = [NSFileManager defaultManager];
    if (![fm fileExistsAtPath:snapshotPath] || ![fm fileExistsAtPath:metaPath]) return NO;

    NSString *savedMeta = [[NSString stringWithContentsOfFile:metaPath encoding:NSUTF8StringEncoding error:nil]
                           stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    NSString *expectedMeta = [self snapshotMetaKeyForHash:systemPromptHash];
    if (![savedMeta isEqualToString:expectedMeta]) {
        [fm removeItemAtPath:snapshotPath error:nil];
        [fm removeItemAtPath:metaPath error:nil];
        return NO;
    }

    [self resetLongTermStatesClearingKv:YES];
    [self resetShortTermStates];

    std::vector<llama_token> loaded(static_cast<size_t>(std::max(1, _nCtx)));
    size_t nLoaded = 0;
    const size_t bytes = llama_state_seq_load_file(
        _context, snapshotPath.UTF8String, 0, loaded.data(), loaded.size(), &nLoaded);
    if (bytes == 0 || nLoaded == 0) {
        [self resetLongTermStatesClearingKv:YES];
        return NO;
    }

    loaded.resize(nLoaded);
    _systemTokens = std::move(loaded);
    _systemPromptPos = static_cast<llama_pos>(nLoaded);
    _currentPos = static_cast<llama_pos>(nLoaded);
    if (systemPrompt.length > 0) {
        _chatMsgs.push_back({"system", systemPrompt.UTF8String});
    }
    _systemMsgCount = _chatMsgs.size();
    return YES;
}

- (BOOL)resetToSystemPrompt {
    if (!_context || _systemPromptPos <= 0) return NO;
    llama_memory_seq_rm(llama_get_memory(_context), 0, _systemPromptPos, -1);
    if (_chatMsgs.size() > _systemMsgCount) {
        _chatMsgs.resize(_systemMsgCount);
    }
    _currentPos = _systemPromptPos;
    [self resetShortTermStates];
    return YES;
}

- (BOOL)rebuildSamplerWithGrammar:(const std::string &)grammarStr {
    if (_sampler != nullptr) {
        llama_sampler_free(_sampler);
        _sampler = nullptr;
    }
    auto chainParams = llama_sampler_chain_default_params();
    llama_sampler *chain = llama_sampler_chain_init(chainParams);
    if (!chain) return NO;

    const llama_vocab *vocab = llama_model_get_vocab(_model);
    if (!grammarStr.empty()) {
        // Rebuilt fresh every turn to avoid terminal-state lock seen in upstream reset()
        llama_sampler *grmr = llama_sampler_init_grammar(vocab, grammarStr.c_str(), "root");
        if (!grmr) {
            llama_sampler_free(chain);
            return NO;
        }
        llama_sampler_chain_add(chain, grmr);
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(chain, llama_sampler_init_temp(kDefaultTemp));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }
    _sampler = chain;
    return YES;
}

- (void)commitAssistantTurnIfNeeded {
    if (!_assistantCommitted) {
        _chatMsgs.push_back({"assistant", _assistantSs.str()});
        _assistantCommitted = true;
    }
}

- (void)generateResponseForPrompt:(NSString *)userPrompt
                    predictLength:(int)predictLength
                          grammar:(NSString *)grammar
                  disableThinking:(BOOL)disableThinking
                          onToken:(void (^)(NSString *))onToken
                     shouldCancel:(BOOL (^)(void))shouldCancel
                       completion:(void (^)(NSError *))completion {
    if (!_model || !_context || userPrompt.length == 0) {
        completion(make_llama_error(20, @"Model not ready or prompt empty."));
        return;
    }

    [self resetShortTermStates];

    const std::string grammarStr = grammar ? grammar.UTF8String : "";
    if (![self rebuildSamplerWithGrammar:grammarStr]) {
        completion(make_llama_error(21, @"Failed to parse or initialize GBNF grammar sampler."));
        return;
    }

    ChatEntry userEntry{"user", userPrompt.UTF8String};
    std::string formatted = format_single_delta(_model, _chatMsgs, userEntry, true);
    _chatMsgs.push_back(userEntry);

    if (disableThinking && _isQwen3) {
        formatted += kQwen3EmptyThink;
    }

    const llama_vocab *vocab = llama_model_get_vocab(_model);
    auto tokens = tokenize_text(vocab, formatted, false, true);
    if (tokens.empty()) {
        completion(make_llama_error(22, @"User prompt tokenized to 0 tokens."));
        return;
    }

    const int nCtx = static_cast<int>(llama_n_ctx(_context));
    const int maxUsable = nCtx - kOverflowHeadroom;
    const int maxPromptTokens = maxUsable - std::min(_systemPromptPos, maxUsable - 1);
    if (maxPromptTokens <= 0) {
        completion(make_llama_error(23, @"No context capacity remaining."));
        return;
    }
    if (static_cast<int>(tokens.size()) > maxPromptTokens) {
        tokens.resize(static_cast<size_t>(maxPromptTokens));
    }

    if (![self decodeTokens:tokens computeLastLogit:YES]) {
        completion(make_llama_error(24, @"Prompt decode failed."));
        return;
    }

    _maxPredictTokens = std::max(0, predictLength);
    _generatedTokens = 0;
    _assistantCommitted = false;

    while (_generatedTokens < _maxPredictTokens) {
        if (shouldCancel && shouldCancel()) break;

        if (_currentPos >= static_cast<int>(llama_n_ctx(_context)) - kOverflowHeadroom) {
            if (![self shiftContextIfPossible]) break;
        }

        const llama_token nextTok = llama_sampler_sample(_sampler, _context, -1);
        llama_sampler_accept(_sampler, nextTok);

        batch_clear(_batch);
        batch_add(_batch, nextTok, _currentPos, 0, true);
        if (llama_decode(_context, _batch) != 0) break;

        _currentPos++;
        _generatedTokens++;

        if (llama_vocab_is_eog(vocab, nextTok)) break;

        _cachedUtf8 += token_to_piece_str(vocab, nextTok);
        if (is_valid_utf8(_cachedUtf8.c_str())) {
            NSString *piece = [NSString stringWithUTF8String:_cachedUtf8.c_str()];
            if (piece.length > 0 && onToken) onToken(piece);
            _assistantSs << _cachedUtf8;
            _cachedUtf8.clear();
        }
    }

    [self commitAssistantTurnIfNeeded];
    completion(nil);
}

- (NSString *)benchmarkWithPromptTokens:(int)pp
                              genTokens:(int)tg
                               parallel:(int)pl
                                   runs:(int)nr {
    if (!_model) return @"Model not loaded! Bench aborted.";
    if (pp <= 0 || tg < 0 || pl <= 0 || nr <= 0) return @"Invalid benchmark parameters.";

    const int benchCtx = std::max(kBatchSize, pp + tg + 16);
    llama_context *ctx = [self createContextWithModel:_model nCtx:benchCtx useQ8Kv:_useQ8Kv];
    if (!ctx) return @"Failed to init benchmark context.";

    llama_batch b = llama_batch_init(std::max(kBatchSize, pl), 0, 1);
    double ppAvg = 0, tgAvg = 0, ppSq = 0, tgSq = 0;
    bool failed = false;

    for (int r = 0; r < nr; ++r) {
        llama_memory_clear(llama_get_memory(ctx), false);
        const int64_t t0 = ggml_time_us();
        for (int off = 0; off < pp; off += kBatchSize) {
            const int chunk = std::min(kBatchSize, pp - off);
            batch_clear(b);
            for (int i = 0; i < chunk; ++i) {
                batch_add(b, 0, off + i, 0, (off + i == pp - 1));
            }
            if (llama_decode(ctx, b) != 0) { failed = true; break; }
        }
        const int64_t t1 = ggml_time_us();
        if (failed) break;

        llama_memory_clear(llama_get_memory(ctx), false);
        const int64_t t2 = ggml_time_us();
        for (int i = 0; i < tg; ++i) {
            batch_clear(b);
            for (int j = 0; j < pl; ++j) {
                batch_add(b, 0, i, j, true);
            }
            if (llama_decode(ctx, b) != 0) { failed = true; break; }
        }
        const int64_t t3 = ggml_time_us();
        if (failed) break;

        const double dtPP = double(t1 - t0) / 1e6;
        const double dtTG = double(t3 - t2) / 1e6;
        const double spPP = dtPP > 0 ? double(pp) / dtPP : 0.0;
        const double spTG = (tg > 0 && dtTG > 0) ? double(pl * tg) / dtTG : 0.0;
        ppAvg += spPP; tgAvg += spTG;
        ppSq += spPP * spPP; tgSq += spTG * spTG;
    }

    llama_batch_free(b);
    llama_free(ctx);
    if (failed) return @"Benchmark aborted due to llama_decode() failure.";

    ppAvg /= double(nr);
    tgAvg /= double(nr);
    const double ppStd = nr > 1 ? std::sqrt(std::max(0.0, (ppSq - nr * ppAvg * ppAvg) / (nr - 1))) : 0.0;
    const double tgStd = nr > 1 ? std::sqrt(std::max(0.0, (tgSq - nr * tgAvg * tgAvg) / (nr - 1))) : 0.0;

    char desc[128] = {0};
    llama_model_desc(_model, desc, sizeof(desc));
    const double sizeGiB = double(llama_model_size(_model)) / (1024.0 * 1024.0 * 1024.0);
    const double paramsB = double(llama_model_n_params(_model)) / 1e9;
    const char *backend = (_nGpuLayersActive > 0) ? "Metal" : "CPU";

    std::ostringstream out;
    out << std::setprecision(3);
    out << "| model | size | params | backend | test | t/s |\n";
    out << "| --- | --- | --- | --- | --- | --- |\n";
    out << "| " << desc << " | " << sizeGiB << "GiB | " << paramsB << "B | " << backend
        << " | pp " << pp << " | " << ppAvg << " ± " << ppStd << " |\n";
    out << "| " << desc << " | " << sizeGiB << "GiB | " << paramsB << "B | " << backend
        << " | tg " << tg << " | " << tgAvg << " ± " << tgStd << " |\n";
    return [NSString stringWithUTF8String:out.str().c_str()];
}

- (NSString *)backendInfo {
    const char *hw = (_nGpuLayersActive > 0) ? "Metal" : "CPU";
    return [NSString stringWithFormat:@"backend=%s, gpu_layers_req=%d, gpu_layers_active=%d, n_ctx=%d, kv=%s, is_qwen3=%s",
            hw, _nGpuLayersRequested, _nGpuLayersActive, _nCtx, _useQ8Kv ? "Q8_0" : "F16", _isQwen3 ? "true" : "false"];
}

@end
