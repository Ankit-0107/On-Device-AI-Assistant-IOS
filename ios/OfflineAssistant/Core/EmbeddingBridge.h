#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/**
 * Isolated Objective-C++ embedding bridge for local GGUF embedding models
 * (e.g., embeddinggemma-300M-Q8_0.gguf with MEAN pooling + MRL truncation + L2 normalization).
 */
@interface EmbeddingBridge : NSObject

@property (nonatomic, readonly) BOOL isLoaded;
@property (nonatomic, readonly) int fullDimension;

- (BOOL)loadModelAtPath:(NSString *)modelPath
            contextSize:(int)contextSize
                threads:(int)threads
                  error:(NSError * _Nullable * _Nullable)error;

- (nullable NSArray<NSNumber *> *)embedText:(NSString *)text
                                  targetDim:(int)targetDim
                                      error:(NSError * _Nullable * _Nullable)error;

- (void)unload;

@end

NS_ASSUME_NONNULL_END
