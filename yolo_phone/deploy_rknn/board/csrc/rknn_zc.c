#define _POSIX_C_SOURCE 200809L

#include "rknn_zc.h"
#include "rknn_api.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NUM_SCALES 3
#define REG_MAX 16
#define NUM_KPTS 17

typedef struct {
    int scale_idx;
    int hw;
    int x;
    int y;
    float stride;
    float score;
    float x1;
    float y1;
    float x2;
    float y2;
} ZcCand;

struct RknnZcModel {
    rknn_context ctx;
    int task_type;
    int imgsz;
    int in_h;
    int in_w;
    int in_c;
    int in_bytes;
    uint32_t n_output;

    rknn_tensor_attr in_attr;
    rknn_tensor_mem* in_mem;

    rknn_tensor_attr out_attrs[9];
    rknn_tensor_mem* out_mems[9];

    ZcCand* cands;
    int cands_cap;
};

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
static _Thread_local char g_last_err[512] = "";
#else
static __thread char g_last_err[512] = "";
#endif

static void set_error(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_err, sizeof(g_last_err), fmt, ap);
    va_end(ap);
}

const char* rknn_zc_last_error(void) {
    return g_last_err;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline float clampf_range(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float fp16_bits_to_f32(uint16_t h) {
#if defined(__aarch64__) || defined(__FLT16_MANT_DIG__)
    __fp16 f16;
    memcpy(&f16, &h, sizeof(f16));
    return (float)f16;
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (uint32_t)(h & 0x7C00u) >> 10;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

static inline float read_tensor_elem(const rknn_tensor_attr* attr, const void* base, size_t idx) {
    switch (attr->type) {
    case RKNN_TENSOR_INT8: {
        int8_t q = ((const int8_t*)base)[idx];
        if (attr->qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) {
            return ((float)((int32_t)q - attr->zp)) * attr->scale;
        }
        return (float)q;
    }
    case RKNN_TENSOR_FLOAT16:
        return fp16_bits_to_f32(((const uint16_t*)base)[idx]);
    case RKNN_TENSOR_FLOAT32:
        return ((const float*)base)[idx];
    default:
        return 0.0f;
    }
}

static int ensure_cands_cap(RknnZcModel* m, int needed) {
    if (needed <= m->cands_cap) {
        return 0;
    }
    int new_cap = m->cands_cap > 0 ? m->cands_cap : 256;
    while (new_cap < needed) {
        new_cap *= 2;
    }
    ZcCand* next = (ZcCand*)realloc(m->cands, (size_t)new_cap * sizeof(ZcCand));
    if (!next) {
        set_error("Out of memory growing candidate buffer to %d", new_cap);
        return -1;
    }
    m->cands = next;
    m->cands_cap = new_cap;
    return 0;
}

static int cmp_cand_desc(const void* a, const void* b) {
    const ZcCand* ca = (const ZcCand*)a;
    const ZcCand* cb = (const ZcCand*)b;
    if (cb->score > ca->score) return 1;
    if (cb->score < ca->score) return -1;
    if (cb->scale_idx != ca->scale_idx) return (cb->scale_idx > ca->scale_idx) ? 1 : -1;
    if (cb->y != ca->y) return (cb->y > ca->y) ? 1 : -1;
    if (cb->x != ca->x) return (cb->x > ca->x) ? 1 : -1;
    return 0;
}

static float box_iou(const ZcCand* a, const ZcCand* b) {
    float xx1 = a->x1 > b->x1 ? a->x1 : b->x1;
    float yy1 = a->y1 > b->y1 ? a->y1 : b->y1;
    float xx2 = a->x2 < b->x2 ? a->x2 : b->x2;
    float yy2 = a->y2 < b->y2 ? a->y2 : b->y2;
    float iw = xx2 - xx1;
    float ih = yy2 - yy1;
    if (iw <= 0.0f || ih <= 0.0f) {
        return 0.0f;
    }
    float inter = iw * ih;
    float area_a = (a->x2 > a->x1 ? (a->x2 - a->x1) : 0.0f) * (a->y2 > a->y1 ? (a->y2 - a->y1) : 0.0f);
    float area_b = (b->x2 > b->x1 ? (b->x2 - b->x1) : 0.0f) * (b->y2 > b->y1 ? (b->y2 - b->y1) : 0.0f);
    return inter / (area_a + area_b - inter + 1e-7f);
}

static void decode_dfl_cell(
    const rknn_tensor_attr* box_attr,
    const void* box_base,
    int hw,
    int x,
    int y,
    float stride,
    float* out_x1,
    float* out_y1,
    float* out_x2,
    float* out_y2
) {
    size_t plane = (size_t)hw * (size_t)hw;
    size_t cell_off = (size_t)y * (size_t)hw + (size_t)x;
    float dist[4];
    for (int side = 0; side < 4; side++) {
        float logits[REG_MAX];
        float max_v = -1e30f;
        for (int b = 0; b < REG_MAX; b++) {
            size_t elem_idx = (size_t)(side * REG_MAX + b) * plane + cell_off;
            float v = read_tensor_elem(box_attr, box_base, elem_idx);
            logits[b] = v;
            if (v > max_v) {
                max_v = v;
            }
        }
        float exp_sum = 0.0f;
        float weighted = 0.0f;
        for (int b = 0; b < REG_MAX; b++) {
            float ev = expf(logits[b] - max_v);
            exp_sum += ev;
            weighted += ev * (float)b;
        }
        dist[side] = exp_sum > 0.0f ? (weighted / exp_sum) : 0.0f;
    }
    float cx = (float)x + 0.5f;
    float cy = (float)y + 0.5f;
    *out_x1 = (cx - dist[0]) * stride;
    *out_y1 = (cy - dist[1]) * stride;
    *out_x2 = (cx + dist[2]) * stride;
    *out_y2 = (cy + dist[3]) * stride;
}

static uint8_t* read_file_bytes(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        set_error("Failed to open RKNN file: %s", path ? path : "(null)");
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        set_error("fseek failed for %s", path);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        set_error("Invalid RKNN file size (%ld) for %s", sz, path);
        return NULL;
    }
    rewind(f);
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        set_error("Out of memory reading %s (%ld bytes)", path, sz);
        return NULL;
    }
    size_t nread = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (nread != (size_t)sz) {
        free(buf);
        set_error("Short read on %s (%zu / %ld)", path, nread, sz);
        return NULL;
    }
    *out_len = (size_t)sz;
    return buf;
}

static int validate_output_shape(
    const rknn_tensor_attr* attr,
    uint32_t expected_c,
    uint32_t expected_hw,
    int out_idx
) {
    if (attr->fmt != RKNN_TENSOR_NCHW || attr->n_dims != 4) {
        set_error(
            "Output[%d] expected 4D NCHW, got fmt=%d n_dims=%u",
            out_idx, (int)attr->fmt, attr->n_dims
        );
        return -1;
    }
    if (attr->dims[0] != 1 || attr->dims[1] != expected_c ||
        attr->dims[2] != expected_hw || attr->dims[3] != expected_hw) {
        set_error(
            "Output[%d] shape [%u,%u,%u,%u] != [1,%u,%u,%u]",
            out_idx,
            attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
            expected_c, expected_hw, expected_hw
        );
        return -1;
    }
    if (attr->type != RKNN_TENSOR_INT8 &&
        attr->type != RKNN_TENSOR_FLOAT16 &&
        attr->type != RKNN_TENSOR_FLOAT32) {
        set_error("Output[%d] unsupported tensor type=%d", out_idx, (int)attr->type);
        return -1;
    }
    return 0;
}

RknnZcModel* rknn_zc_open(const char* model_path, int task_type) {
    if (!model_path || (task_type != RKNN_ZC_TASK_PHONE && task_type != RKNN_ZC_TASK_POSE)) {
        set_error("Invalid arguments to rknn_zc_open (task_type=%d)", task_type);
        return NULL;
    }
    size_t model_len = 0;
    uint8_t* model_bytes = read_file_bytes(model_path, &model_len);
    if (!model_bytes) {
        return NULL;
    }

    RknnZcModel* m = (RknnZcModel*)calloc(1, sizeof(RknnZcModel));
    if (!m) {
        free(model_bytes);
        set_error("Out of memory allocating RknnZcModel");
        return NULL;
    }
    m->task_type = task_type;

    int rc = rknn_init(&m->ctx, model_bytes, (uint32_t)model_len, 0, NULL);
    free(model_bytes);
    if (rc != RKNN_SUCC) {
        set_error("rknn_init failed (%d) for %s", rc, model_path);
        free(m);
        return NULL;
    }

    rknn_input_output_num io_num;
    memset(&io_num, 0, sizeof(io_num));
    rc = rknn_query(m->ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (rc != RKNN_SUCC) {
        set_error("rknn_query(IN_OUT_NUM) failed (%d)", rc);
        rknn_zc_close(m);
        return NULL;
    }
    uint32_t expected_outputs = (task_type == RKNN_ZC_TASK_PHONE) ? 6u : 9u;
    if (io_num.n_input != 1 || io_num.n_output != expected_outputs) {
        set_error(
            "Unexpected IO count (in=%u, out=%u), expected (1, %u)",
            io_num.n_input, io_num.n_output, expected_outputs
        );
        rknn_zc_close(m);
        return NULL;
    }
    m->n_output = io_num.n_output;

    memset(&m->in_attr, 0, sizeof(m->in_attr));
    m->in_attr.index = 0;
    rc = rknn_query(m->ctx, RKNN_QUERY_INPUT_ATTR, &m->in_attr, sizeof(m->in_attr));
    if (rc != RKNN_SUCC || m->in_attr.n_dims != 4) {
        set_error("rknn_query(INPUT_ATTR) failed (%d, n_dims=%u)", rc, m->in_attr.n_dims);
        rknn_zc_close(m);
        return NULL;
    }
    int h, w, c;
    if (m->in_attr.fmt == RKNN_TENSOR_NHWC) {
        h = (int)m->in_attr.dims[1];
        w = (int)m->in_attr.dims[2];
        c = (int)m->in_attr.dims[3];
    } else if (m->in_attr.fmt == RKNN_TENSOR_NCHW) {
        c = (int)m->in_attr.dims[1];
        h = (int)m->in_attr.dims[2];
        w = (int)m->in_attr.dims[3];
    } else {
        set_error("Unsupported input format: %d", (int)m->in_attr.fmt);
        rknn_zc_close(m);
        return NULL;
    }
    if (h != w || c != 3 || h <= 0 || (h % 32) != 0) {
        set_error("Expected square H=W divisible by 32 and C=3, got %dx%dx%d", h, w, c);
        rknn_zc_close(m);
        return NULL;
    }
    m->imgsz = h;
    m->in_h = h;
    m->in_w = w;
    m->in_c = c;
    m->in_bytes = h * w * c;

    m->in_attr.type = RKNN_TENSOR_UINT8;
    m->in_attr.fmt = RKNN_TENSOR_NHWC;
    m->in_attr.pass_through = 0;
    uint32_t in_alloc = m->in_attr.size_with_stride > (uint32_t)m->in_bytes
        ? m->in_attr.size_with_stride
        : (uint32_t)m->in_bytes;
    m->in_mem = rknn_create_mem(m->ctx, in_alloc);
    if (!m->in_mem) {
        set_error("rknn_create_mem failed for input (%u bytes)", in_alloc);
        rknn_zc_close(m);
        return NULL;
    }
    rc = rknn_set_io_mem(m->ctx, m->in_mem, &m->in_attr);
    if (rc != RKNN_SUCC) {
        set_error("rknn_set_io_mem failed for input (%d)", rc);
        rknn_zc_close(m);
        return NULL;
    }

    int stride_group = (task_type == RKNN_ZC_TASK_PHONE) ? 2 : 3;
    for (uint32_t i = 0; i < m->n_output; i++) {
        memset(&m->out_attrs[i], 0, sizeof(rknn_tensor_attr));
        m->out_attrs[i].index = i;
        rc = rknn_query(m->ctx, RKNN_QUERY_OUTPUT_ATTR, &m->out_attrs[i], sizeof(rknn_tensor_attr));
        if (rc != RKNN_SUCC) {
            set_error("rknn_query(OUTPUT_ATTR[%u]) failed (%d)", i, rc);
            rknn_zc_close(m);
            return NULL;
        }
        int s = (int)i / stride_group;
        int slot = (int)i % stride_group;
        uint32_t expected_hw = (uint32_t)(m->imgsz / (8 << s));
        uint32_t expected_c = (slot == 0) ? 64u : ((slot == 1) ? 1u : 51u);
        if (validate_output_shape(&m->out_attrs[i], expected_c, expected_hw, (int)i) != 0) {
            rknn_zc_close(m);
            return NULL;
        }
        uint32_t out_alloc = m->out_attrs[i].size_with_stride > m->out_attrs[i].size
            ? m->out_attrs[i].size_with_stride
            : m->out_attrs[i].size;
        m->out_mems[i] = rknn_create_mem(m->ctx, out_alloc);
        if (!m->out_mems[i]) {
            set_error("rknn_create_mem failed for output[%u] (%u bytes)", i, out_alloc);
            rknn_zc_close(m);
            return NULL;
        }
        rc = rknn_set_io_mem(m->ctx, m->out_mems[i], &m->out_attrs[i]);
        if (rc != RKNN_SUCC) {
            set_error("rknn_set_io_mem failed for output[%u] (%d)", i, rc);
            rknn_zc_close(m);
            return NULL;
        }
    }

    if (ensure_cands_cap(m, 256) != 0) {
        rknn_zc_close(m);
        return NULL;
    }
    return m;
}

uint8_t* rknn_zc_input_ptr(
    RknnZcModel* m,
    int* out_h,
    int* out_w,
    int* out_c,
    int* out_bytes
) {
    if (!m || !m->in_mem || !m->in_mem->virt_addr) {
        set_error("rknn_zc_input_ptr called on invalid/closed model");
        return NULL;
    }
    if (out_h) *out_h = m->in_h;
    if (out_w) *out_w = m->in_w;
    if (out_c) *out_c = m->in_c;
    if (out_bytes) *out_bytes = m->in_bytes;
    return (uint8_t*)m->in_mem->virt_addr;
}

static int collect_candidates(
    RknnZcModel* m,
    int stride_group,
    float conf_thr,
    int* out_count
) {
    int count = 0;
    for (int s = 0; s < NUM_SCALES; s++) {
        int stride = 8 << s;
        int hw = m->imgsz / stride;
        const rknn_tensor_attr* box_attr = &m->out_attrs[s * stride_group + 0];
        const rknn_tensor_attr* cls_attr = &m->out_attrs[s * stride_group + 1];
        const void* box_base = m->out_mems[s * stride_group + 0]->virt_addr;
        const void* cls_base = m->out_mems[s * stride_group + 1]->virt_addr;

        if (cls_attr->type == RKNN_TENSOR_INT8 &&
            cls_attr->qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC &&
            cls_attr->scale > 0.0f) {
            const int8_t* cls_i8 = (const int8_t*)cls_base;
            float q_est = (conf_thr / cls_attr->scale) + (float)cls_attr->zp;
            int q_floor = (int)floorf(q_est) - 1;
            if (q_floor > 127) {
                continue;
            }
            int8_t q_thr = q_floor < -128 ? (int8_t)-128 : (int8_t)q_floor;
            int32_t zp = cls_attr->zp;
            float scale = cls_attr->scale;
            for (int y = 0; y < hw; y++) {
                int row_off = y * hw;
                for (int x = 0; x < hw; x++) {
                    int8_t qv = cls_i8[row_off + x];
                    if (qv < q_thr) {
                        continue;
                    }
                    float score = (float)((int32_t)qv - zp) * scale;
                    if (score < conf_thr) {
                        continue;
                    }
                    if (ensure_cands_cap(m, count + 1) != 0) {
                        return -1;
                    }
                    ZcCand* cand = &m->cands[count++];
                    cand->scale_idx = s;
                    cand->hw = hw;
                    cand->x = x;
                    cand->y = y;
                    cand->stride = (float)stride;
                    cand->score = score;
                    decode_dfl_cell(
                        box_attr, box_base, hw, x, y, (float)stride,
                        &cand->x1, &cand->y1, &cand->x2, &cand->y2
                    );
                }
            }
        } else {
            for (int y = 0; y < hw; y++) {
                size_t row_off = (size_t)y * (size_t)hw;
                for (int x = 0; x < hw; x++) {
                    float score = read_tensor_elem(cls_attr, cls_base, row_off + (size_t)x);
                    if (score < conf_thr) {
                        continue;
                    }
                    if (ensure_cands_cap(m, count + 1) != 0) {
                        return -1;
                    }
                    ZcCand* cand = &m->cands[count++];
                    cand->scale_idx = s;
                    cand->hw = hw;
                    cand->x = x;
                    cand->y = y;
                    cand->stride = (float)stride;
                    cand->score = score;
                    decode_dfl_cell(
                        box_attr, box_base, hw, x, y, (float)stride,
                        &cand->x1, &cand->y1, &cand->x2, &cand->y2
                    );
                }
            }
        }
    }
    *out_count = count;
    return 0;
}

static int apply_nms_inplace(ZcCand* cands, int count, float nms_iou) {
    if (count <= 0) {
        return 0;
    }
    qsort(cands, (size_t)count, sizeof(ZcCand), cmp_cand_desc);
    int keep_count = 0;
    for (int i = 0; i < count; i++) {
        int suppressed = 0;
        for (int k = 0; k < keep_count; k++) {
            if (box_iou(&cands[i], &cands[k]) > nms_iou) {
                suppressed = 1;
                break;
            }
        }
        if (!suppressed) {
            cands[keep_count++] = cands[i];
        }
    }
    return keep_count;
}

int rknn_zc_infer_phone(
    RknnZcModel* m,
    float conf_thr,
    float nms_iou,
    float ratio,
    float pad_x,
    float pad_y,
    float orig_w,
    float orig_h,
    RknnZcDet* out_dets,
    int max_dets,
    float* out_npu_ms,
    float* out_post_ms
) {
    if (!m || m->task_type != RKNN_ZC_TASK_PHONE || ratio <= 0.0f) {
        set_error("Invalid phone inference context or ratio");
        return -1;
    }
    double t0 = now_ms();
    int rc = rknn_run(m->ctx, NULL);
    double t1 = now_ms();
    if (out_npu_ms) *out_npu_ms = (float)(t1 - t0);
    if (rc != RKNN_SUCC) {
        set_error("rknn_run (phone) failed (%d)", rc);
        if (out_post_ms) *out_post_ms = 0.0f;
        return -1;
    }

    int n_cands = 0;
    if (collect_candidates(m, 2, conf_thr, &n_cands) != 0) {
        if (out_post_ms) *out_post_ms = (float)(now_ms() - t1);
        return -1;
    }
    int kept = apply_nms_inplace(m->cands, n_cands, nms_iou);
    int limit = (out_dets && max_dets > 0) ? (kept < max_dets ? kept : max_dets) : 0;
    float inv_ratio = 1.0f / ratio;
    for (int i = 0; i < limit; i++) {
        const ZcCand* c = &m->cands[i];
        out_dets[i].x1 = clampf_range((c->x1 - pad_x) * inv_ratio, 0.0f, orig_w);
        out_dets[i].y1 = clampf_range((c->y1 - pad_y) * inv_ratio, 0.0f, orig_h);
        out_dets[i].x2 = clampf_range((c->x2 - pad_x) * inv_ratio, 0.0f, orig_w);
        out_dets[i].y2 = clampf_range((c->y2 - pad_y) * inv_ratio, 0.0f, orig_h);
        out_dets[i].score = c->score;
    }
    if (out_post_ms) *out_post_ms = (float)(now_ms() - t1);
    return limit;
}

int rknn_zc_infer_pose(
    RknnZcModel* m,
    const uint8_t* opt_rgb_src,
    int src_bytes,
    float conf_thr,
    float nms_iou,
    float ratio,
    float pad_x,
    float pad_y,
    float orig_w,
    float orig_h,
    RknnZcPose* out_poses,
    int max_poses,
    float* out_npu_ms,
    float* out_post_ms
) {
    if (!m || m->task_type != RKNN_ZC_TASK_POSE || ratio <= 0.0f) {
        set_error("Invalid pose inference context or ratio");
        return -1;
    }
    if (opt_rgb_src != NULL && opt_rgb_src != (const uint8_t*)m->in_mem->virt_addr) {
        if (src_bytes != m->in_bytes) {
            set_error("Pose input byte count mismatch: got %d expected %d", src_bytes, m->in_bytes);
            return -1;
        }
        memcpy(m->in_mem->virt_addr, opt_rgb_src, (size_t)src_bytes);
    }

    double t0 = now_ms();
    int rc = rknn_run(m->ctx, NULL);
    double t1 = now_ms();
    if (out_npu_ms) *out_npu_ms = (float)(t1 - t0);
    if (rc != RKNN_SUCC) {
        set_error("rknn_run (pose) failed (%d)", rc);
        if (out_post_ms) *out_post_ms = 0.0f;
        return -1;
    }

    int n_cands = 0;
    if (collect_candidates(m, 3, conf_thr, &n_cands) != 0) {
        if (out_post_ms) *out_post_ms = (float)(now_ms() - t1);
        return -1;
    }
    int kept = apply_nms_inplace(m->cands, n_cands, nms_iou);
    int limit = (out_poses && max_poses > 0) ? (kept < max_poses ? kept : max_poses) : 0;
    float inv_ratio = 1.0f / ratio;

    for (int i = 0; i < limit; i++) {
        const ZcCand* c = &m->cands[i];
        out_poses[i].x1 = clampf_range((c->x1 - pad_x) * inv_ratio, 0.0f, orig_w);
        out_poses[i].y1 = clampf_range((c->y1 - pad_y) * inv_ratio, 0.0f, orig_h);
        out_poses[i].x2 = clampf_range((c->x2 - pad_x) * inv_ratio, 0.0f, orig_w);
        out_poses[i].y2 = clampf_range((c->y2 - pad_y) * inv_ratio, 0.0f, orig_h);
        out_poses[i].score = c->score;

        const rknn_tensor_attr* kpt_attr = &m->out_attrs[c->scale_idx * 3 + 2];
        const void* kpt_base = m->out_mems[c->scale_idx * 3 + 2]->virt_addr;
        size_t plane = (size_t)c->hw * (size_t)c->hw;
        size_t cell_off = (size_t)c->y * (size_t)c->hw + (size_t)c->x;
        for (int k = 0; k < NUM_KPTS; k++) {
            float rx = read_tensor_elem(kpt_attr, kpt_base, (size_t)(k * 3 + 0) * plane + cell_off);
            float ry = read_tensor_elem(kpt_attr, kpt_base, (size_t)(k * 3 + 1) * plane + cell_off);
            float rv = read_tensor_elem(kpt_attr, kpt_base, (size_t)(k * 3 + 2) * plane + cell_off);
            float kx_lb = (rx * 2.0f + (float)c->x) * c->stride;
            float ky_lb = (ry * 2.0f + (float)c->y) * c->stride;
            float rv_c = clampf_range(rv, -50.0f, 50.0f);
            out_poses[i].kpts[k][0] = clampf_range((kx_lb - pad_x) * inv_ratio, 0.0f, orig_w);
            out_poses[i].kpts[k][1] = clampf_range((ky_lb - pad_y) * inv_ratio, 0.0f, orig_h);
            out_poses[i].kpts[k][2] = 1.0f / (1.0f + expf(-rv_c));
        }
    }
    if (out_post_ms) *out_post_ms = (float)(now_ms() - t1);
    return limit;
}

void rknn_zc_close(RknnZcModel* m) {
    if (!m) {
        return;
    }
    if (m->in_mem && m->ctx) {
        rknn_destroy_mem(m->ctx, m->in_mem);
        m->in_mem = NULL;
    }
    for (uint32_t i = 0; i < 9; i++) {
        if (m->out_mems[i] && m->ctx) {
            rknn_destroy_mem(m->ctx, m->out_mems[i]);
            m->out_mems[i] = NULL;
        }
    }
    if (m->ctx) {
        rknn_destroy(m->ctx);
        m->ctx = 0;
    }
    free(m->cands);
    m->cands = NULL;
    free(m);
}
