import os

from pipeline_service_debug import SparseRecon
# from pipeline_jiang3_debug import SparseRecon

import json
import time

# pose_method = pi3 or vggt or data_verify
# CUDA_VISIBLE_DEVICES=4,5,6,7 python run_vid_gen_single_zj_test_new_V008.py 

'''
    功能说明：
    img_dir: str                    输入图片路径
        use_input_icc_drop: bool        独立转为 sRGB 并去除 ICC，结果存到 image_icc
        use_resize_drop: bool           重建存图和 COLMAP 对齐到 img_size，不缩放 DA3/视频生成输入
    run_DA3: bool                   是否用DA3估计位姿
        use_enhance_crop: bool          画面中心增强
        use_view_extrapolation: bool    视角外插
    run_livephoto: bool             是否用livephoto进行视角扩充
        livephoto_captioner: bool      是否使用 Qwen 生成 LivePhoto 正向提示词
        livephoto_model_offload: bool  是否将 LivePhoto T5 和 DiT 卸载到 CPU
        livephoto_vae_offload: bool    是否在单次生成内将 VAE 卸载到 CPU
    run_gen_video: bool             是否进行视频生成
        video_lora_weight: float       首尾帧实验 LoRA 权重，默认 1.0
        video_guidance_scale: float    多图视频 CFG，默认 4.5，与训练 validation 一致；设 0 可对比旧设置
        video_lora_alpha: float        PEFT 权重缺省 alpha，训练配置为 32（rank=64）
        video_offload: bool            多图 Wan 推理启用 CPU offload，默认关闭
        video_vae_offload: bool        多图 VAE 搬到 CPU，video_offload 开启时强制卸载
        video_warmup: bool             是否启用多图视频预热，默认开启
        video_warmup_sizes: list       多图预热尺寸列表，顺序为 [高, 宽]，空列表关闭
        gen_vid_fps: int                视频生成保存fps
    run_3dgs_iter: bool             是否稠密重建
    debug: bool                     额外保存 DA3 RGB/mask 渲染视频和 gen_video 各段视频
'''

if __name__ == "__main__":
    json_str="""{
                "debug":true,
                "use_input_icc_drop":true,
                "use_resize_drop":false,
                
                "run_DA3":true,
                    "use_enhance_crop":true,
                    "use_view_extrapolation":true,

                "run_livephoto":true,
                    "livephoto_captioner":false,
                    "livephoto_model_offload":true,
                    "livephoto_vae_offload":true,
                
                "run_gen_video":true,
                    "view_num":81,
                    "gen_vid_infer_step":8,
                    "video_guidance_scale":4.5,
                    "gen_vid_fps":30,
                    "video_offload":true,
                    "video_vae_offload":true,
                    "video_batch_size":1,
                    "video_warmup":true,
                    "video_warmup_sizes":[[1920,1088]],
                "world_size":2,

                "run_3dgs_iter":true
                }"""
    
    if os.path.exists(json_str):
        with open(json_str, "r") as json_file:
            json_args = json.load(json_file)
            print(f"args from json: {json_args}")
    else:
        json_args = json.loads(json_str)
        print(f"args from json: {json_args}")
    recon = SparseRecon(json_args)

    skip_list = []
    # work_dir = "/mnt/DataPart/PrivateSpace/wujinxiao/00_data/00_0829_synchaisi_image"
    work_dir = "/mnt/DataPart/PrivateSpace/jianghongda/data/test/"
    run_list = os.listdir(work_dir)
    run_list = ["1张_vehicle"]

    for item in sorted(os.listdir(work_dir)):
        if len(run_list) != 0 and item not in run_list:
            continue
        if item in skip_list:
            continue
        if '.' in item:
            continue

        data_dir = os.path.join(work_dir, item)
        if os.path.isdir(data_dir):
            print(f"process {data_dir}")
            export_dir=os.path.join(data_dir,"export")
            recon(work_dir=data_dir, export_dir=export_dir, mode="scene")

