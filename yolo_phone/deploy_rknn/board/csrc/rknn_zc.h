#ifndef RKNN_ZC_H
#define RKNN_ZC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    RKNN_ZC_TASK_PHONE = 0,
    RKNN_ZC_TASK_POSE = 1,
} RknnZcTaskType;

typedef struct {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
} RknnZcDet;

typedef struct {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    float kpts[17][3];
} RknnZcPose;

typedef struct RknnZcModel RknnZcModel;

const char* rknn_zc_last_error(void);

RknnZcModel* rknn_zc_open(const char* model_path, int task_type);

uint8_t* rknn_zc_input_ptr(
    RknnZcModel* m,
    int* out_h,
    int* out_w,
    int* out_c,
    int* out_bytes
);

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
);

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
);

void rknn_zc_close(RknnZcModel* m);

#ifdef __cplusplus
}
#endif

#endif
