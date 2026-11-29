#ifndef GUFO_HF_TOKENIZER_H
#define GUFO_HF_TOKENIZER_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct GufoHfTokenizer GufoHfTokenizer;
typedef void (*GufoHfTokenizerError)(void*, const uint8_t*, size_t);
// 0 success, 1 invalid input, 2 pair exceeds max_tokens, 3 internal error.
int gufo_hf_tokenizer_load(const uint8_t* json, size_t len,
                           GufoHfTokenizer** out, GufoHfTokenizerError error,
                           void* context);
void gufo_hf_tokenizer_free(GufoHfTokenizer* tokenizer);
// The caller serializes access. ids has room for max_tokens int64 values.
int gufo_hf_tokenizer_pair(GufoHfTokenizer* tokenizer, const uint8_t* query,
                           size_t query_len, const uint8_t* document,
                           size_t document_len, bool truncate,
                           size_t max_tokens, int64_t* ids, size_t* count,
                           GufoHfTokenizerError error, void* context);
#ifdef __cplusplus
}
#endif
#endif
