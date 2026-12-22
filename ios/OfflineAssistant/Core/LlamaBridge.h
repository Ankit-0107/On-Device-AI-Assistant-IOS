#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/**
 * Objective-C++ bridge wrapping core llama.h (Metal + CPU fallback) for OfflineAssistant iOS.
 * Matches Android InferenceEngineImpl + ai_chat.cpp semantics through Week 2:
 * - Right-sized mobile context (default 2048) + optional Q8_0 quantized KV cache
 * - GBNF grammar-constrained decoding (rebuilt per turn to avoid terminal-state lock)
 * - Qwen3 non-thinking mode (<think>\n\n</think>\n\n prefill)
 * - KV-cache prefix snapshot save/load + resetToSystemPrompt
 * - Shift-safe token limit tracking & chunked bench() with NaN-clamped std dev
 */
@interface LlamaBridge : NSObject

@property (nonatomic, readonly) BOOL isModelLoaded;
@property (nonatomic, readonly) BOOL isQwen3;
@property (nonatomic, readonly) int activeContextSize;
@property (nonatomic, readonly) int activeGpuLayers;

- (BOOL)loadModelAtPath:(NSString *)modelPath
            contextSize:(int)contextSize
             nGpuLayers:(int)nGpuLayers
         useQuantizedKv:(BOOL)useQuantizedKv
                  error:(NSError * _Nullable * _Nullable)error;

- (BOOL)setSystemPrompt:(NSString *)systemPrompt
                  error:(NSError * _Nullable * _Nullable)error;

- (BOOL)saveSystemPromptSnapshotToPath:(NSString *)snapshotPath
                      systemPromptHash:(NSString *)systemPromptHash;

- (BOOL)loadSystemPromptSnapshotFromPath:(NSString *)snapshotPath
                            systemPrompt:(NSString *)systemPrompt
                        systemPromptHash:(NSString *)systemPromptHash;

- (BOOL)resetToSystemPrompt;

- (void)generateResponseForPrompt:(NSString *)userPrompt
                    predictLength:(int)predictLength
                          grammar:(nullable NSString *)grammar
                  disableThinking:(BOOL)disableThinking
                          onToken:(void (^)(NSString *token))onToken
                     shouldCancel:(BOOL (^)(void))shouldCancel
                       completion:(void (^)(NSError * _Nullable error))completion;

- (NSString *)benchmarkWithPromptTokens:(int)pp
                              genTokens:(int)tg
                               parallel:(int)pl
                                   runs:(int)nr;

- (NSString *)backendInfo;

- (void)unload;

@end

NS_ASSUME_NONNULL_END
