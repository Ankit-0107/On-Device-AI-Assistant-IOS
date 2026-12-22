#import "EmbeddingBridge.h"
#import <llama/llama.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

static void l2_normalize(std::vector<float> &vec) {
    double sumSq = 0.0;
    for (float v : vec) sumSq += double(v) * double(v);
    const double norm = std::sqrt(sumSq);
    if (norm > 1e-12) {
        const float inv = static_cast<float>(1.0 / norm);
        for (float &v : vec) v *= inv;
    }
}

static NSError *make_embed_error(NSInteger code, NSString *msg) {
    return [NSError errorWithDomain:@"OfflineAssistant.EmbeddingBridge"
                               code:code
                           userInfo:@{NSLocalizedDescriptionKey: msg}];
}

@implementation EmbeddingBridge {
    llama_model *_model;
    llama_context *_context;
    int _nCtx;
    int _nEmbd;
}

- (instancetype)init {
    self = [super init];
    if (self) {
        _model = nullptr;
        _context = nullptr;
        _nCtx = 512;
        _nEmbd = 0;
    }
    return self;
}

- (void)dealloc {
    [self unload];
}

- (BOOL)isLoaded { return _model != nullptr && _context != nullptr; }
- (int)fullDimension { return _nEmbd; }

- (void)unload {
    if (_context != nullptr) {
        llama_free(_context);
        _context = nullptr;
    }
    if (_model != nullptr) {
        llama_model_free(_model);
        _model = nullptr;
    }
    _nEmbd = 0;
}

- (BOOL)loadModelAtPath:(NSString *)modelPath
            contextSize:(int)contextSize
                threads:(int)threads
                  error:(NSError **)error {
    [self unload];
    if (modelPath.length == 0 || ![[NSFileManager defaultManager] fileExistsAtPath:modelPath]) {
        if (error) *error = make_embed_error(1, @"Embedding model file not found.");
        return NO;
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; // Keep GPU memory free for the chat LLM on iOS jetsam limits
    llama_model *model = llama_model_load_from_file(modelPath.UTF8String, mp);
    if (!model) {
        if (error) *error = make_embed_error(2, @"Failed to load embedding GGUF.");
        return NO;
    }

    const int safeCtx = std::max(64, contextSize);
    const int safeThreads = std::max(1, std::min(4, threads));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(safeCtx);
    cp.n_batch = static_cast<uint32_t>(safeCtx);
    cp.n_ubatch = static_cast<uint32_t>(safeCtx);
    cp.n_threads = safeThreads;
    cp.n_threads_batch = safeThreads;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED; // Honors MEAN pooling from GGUF metadata

    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        if (error) *error = make_embed_error(3, @"Failed to create embedding context.");
        return NO;
    }

    _model = model;
    _context = ctx;
    _nCtx = safeCtx;
    _nEmbd = llama_model_n_embd(model);
    return YES;
}

- (NSArray<NSNumber *> *)embedText:(NSString *)text
                         targetDim:(int)targetDim
                             error:(NSError **)error {
    if (!_model || !_context || text.length == 0) {
        if (error) *error = make_embed_error(10, @"Embedding engine not ready or input empty.");
        return nil;
    }

    const std::string input = text.UTF8String;
    const llama_vocab *vocab = llama_model_get_vocab(_model);

    int32_t cap = static_cast<int32_t>(input.size()) + 16;
    std::vector<llama_token> tokens(cap);
    int32_t count = llama_tokenize(
        vocab, input.c_str(), static_cast<int32_t>(input.size()),
        tokens.data(), cap, true, false);
    if (count < 0) {
        cap = -count + 8;
        tokens.resize(cap);
        count = llama_tokenize(
            vocab, input.c_str(), static_cast<int32_t>(input.size()),
            tokens.data(), cap, true, false);
    }
    if (count <= 0) {
        if (error) *error = make_embed_error(11, @"Failed to tokenize embedding text.");
        return nil;
    }
    if (count > _nCtx) count = _nCtx;
    tokens.resize(static_cast<size_t>(count));

    llama_memory_clear(llama_get_memory(_context), false);

    llama_batch batch = llama_batch_init(count, 0, 1);
    for (int i = 0; i < count; ++i) {
        batch.token[i]     = tokens[static_cast<size_t>(i)];
        batch.pos[i]       = i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 1;
    }
    batch.n_tokens = count;

    const int rc = llama_decode(_context, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        if (error) *error = make_embed_error(12, @"Embedding llama_decode failed.");
        return nil;
    }

    const enum llama_pooling_type pooling = llama_pooling_type(_context);
    const float *raw = (pooling == LLAMA_POOLING_TYPE_NONE)
        ? llama_get_embeddings_ith(_context, count - 1)
        : llama_get_embeddings_seq(_context, 0);
    if (!raw) {
        if (error) *error = make_embed_error(13, @"Embedding vector pointer was null.");
        return nil;
    }

    // Matryoshka rule: truncate FIRST, then L2-normalize.
    const int outDim = (targetDim > 0 && targetDim < _nEmbd) ? targetDim : _nEmbd;
    std::vector<float> vec(raw, raw + outDim);
    l2_normalize(vec);

    NSMutableArray<NSNumber *> *result = [NSMutableArray arrayWithCapacity:static_cast<NSUInteger>(outDim)];
    for (float v : vec) {
        [result addObject:@(v)];
    }
    return result;
}

@end
