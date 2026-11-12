/* Internal C99 template, intentionally included once per scalar type.
 * Define FWHT_SCALAR_T and FWHT_SCALAR_SUFFIX before including. Keep all
 * scheduling decisions here so integer and floating-point paths stay aligned.
 */
#define FWHT_TYPED_JOIN(prefix, type, suffix) prefix##type##suffix
#define FWHT_TYPED_EXPAND(prefix, type, suffix) FWHT_TYPED_JOIN(prefix, type, suffix)
#define FWHT_TYPED(prefix, suffix) FWHT_TYPED_EXPAND(prefix, FWHT_SCALAR_SUFFIX, suffix)

static void FWHT_TYPED(fwht_butterfly_, _base)(FWHT_SCALAR_T* data, size_t n) {
    for (size_t h = 1; h < n; h *= 2) {
        for (size_t i = 0; i < n; i += h * 2) {
            size_t stride = h * 2;
            if (i + stride < n) {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(data + i + stride, 1, 3);
                __builtin_prefetch(data + i + stride + h, 1, 3);
#endif
            }
            FWHT_TYPED(fwht_process_block_, )(data, i, h);
        }
    }
}

static void FWHT_TYPED(fwht_butterfly_, _parallel_stage)(FWHT_SCALAR_T* data, size_t n, int requested_threads) {
    #pragma omp parallel num_threads(requested_threads)
    {
        int thread_count = omp_get_num_threads();
        size_t tile_size = fwht_openmp_stage_tile_size(n, thread_count);
        size_t tile_blocks = n / tile_size;
        int tile_chunk = fwht_stage_chunk_for_blocks(tile_blocks, thread_count);

        /* Bootstrap: each tile is a full WHT using the cache-oblivious
         * recursive CPU kernel so that the per-tile work stays L2-resident. */
        #pragma omp for schedule(static, tile_chunk)
        for (size_t block = 0; block < tile_blocks; ++block) {
            FWHT_TYPED(fwht_butterfly_, _recursive_cpu)(data + block * tile_size, tile_size);
        }

        /* Merge stages: butterfly between adjacent tiles, doubling each time. */
        for (size_t stage_h = tile_size; stage_h < n; stage_h <<= 1) {
            size_t stride = stage_h << 1;
            size_t blocks = n / stride;

            if (blocks >= (size_t)thread_count) {
                int chunk = fwht_stage_chunk_for_blocks(blocks, thread_count);

                #pragma omp for schedule(static, chunk)
                for (size_t block = 0; block < blocks; ++block) {
                    size_t base = block * stride;

#if defined(__GNUC__) || defined(__clang__)
                    if (block + 1 < blocks) {
                        __builtin_prefetch(data + base + stride, 1, 3);
                        __builtin_prefetch(data + base + stride + stage_h, 1, 3);
                    }
#endif
                    FWHT_TYPED(fwht_process_range_, )(data + base, data + base + stage_h, stage_h);
                }
            } else {
                size_t segments_per_block = fwht_stage_segments_per_block(stage_h,
                                                                          blocks,
                                                                          thread_count);
                size_t segment_len = (stage_h + segments_per_block - 1u) / segments_per_block;
                size_t total_segments = blocks * segments_per_block;

                #pragma omp for schedule(static)
                for (size_t segment = 0; segment < total_segments; ++segment) {
                    size_t block = segment / segments_per_block;
                    size_t segment_index = segment % segments_per_block;
                    size_t offset = segment_index * segment_len;

                    if (offset < stage_h) {
                        size_t count = stage_h - offset;
                        size_t base = block * stride + offset;

                        if (count > segment_len) {
                            count = segment_len;
                        }
                        FWHT_TYPED(fwht_process_range_, )(data + base,
                                               data + base + stage_h,
                                               count);
                    }
                }
            }
        }
    }
}

static void FWHT_TYPED(fwht_combine_, _parallel)(FWHT_SCALAR_T* even,
                                      FWHT_SCALAR_T* odd,
                                      size_t count,
                                      int depth,
                                      int max_depth) {
    if (count <= FWHT_RECURSIVE_CUTOFF || depth >= max_depth) {
        FWHT_TYPED(fwht_process_range_, )(even, odd, count);
        return;
    }

    size_t mid = count >> 1;

    #pragma omp task shared(even, odd) if(depth < max_depth)
    FWHT_TYPED(fwht_combine_, _parallel)(even, odd, mid, depth + 1, max_depth);

    #pragma omp task shared(even, odd) if(depth < max_depth)
    FWHT_TYPED(fwht_combine_, _parallel)(even + mid, odd + mid, count - mid, depth + 1, max_depth);

    #pragma omp taskwait
}

static void FWHT_TYPED(fwht_butterfly_, _recursive)(FWHT_SCALAR_T* data, size_t n, int depth, int max_depth) {
    if (n <= FWHT_RECURSIVE_CUTOFF) {
        FWHT_TYPED(fwht_butterfly_, _base)(data, n);
        return;
    }

    size_t half = n >> 1;

    #pragma omp task shared(data) if(depth < max_depth)
    FWHT_TYPED(fwht_butterfly_, _recursive)(data, half, depth + 1, max_depth);

    #pragma omp task shared(data) if(depth < max_depth)
    FWHT_TYPED(fwht_butterfly_, _recursive)(data + half, half, depth + 1, max_depth);

    #pragma omp taskwait

    FWHT_TYPED(fwht_combine_, _parallel)(data, data + half, half, depth, max_depth);
}

static void FWHT_TYPED(fwht_butterfly_, _openmp)(FWHT_SCALAR_T* data, size_t n, int requested_threads) {
    if (n < 2) {
        return;
    }

#ifdef _OPENMP
    if (omp_in_parallel()) {
        FWHT_TYPED(fwht_butterfly_, )(data, n);
        return;
    }
#endif

    if (n >= fwht_get_openmp_stage_threshold()) {
        FWHT_TYPED(fwht_butterfly_, _parallel_stage)(data, n, requested_threads);
        return;
    }

    #pragma omp parallel num_threads(requested_threads)
    {
        #pragma omp single
        {
            int num_threads = omp_get_num_threads();
            int max_depth = fwht_openmp_task_depth(num_threads);

            FWHT_TYPED(fwht_butterfly_, _recursive)(data, n, 0, max_depth);
        }
    }
}

#undef FWHT_TYPED
#undef FWHT_TYPED_EXPAND
#undef FWHT_TYPED_JOIN
#undef FWHT_SCALAR_T
#undef FWHT_SCALAR_SUFFIX
