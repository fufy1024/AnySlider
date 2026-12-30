import torch, os, json, time
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig
from diffsynth.trainers.utils import DiffusionTrainingModule, ModelLogger, launch_training_task, wan_parser
from diffsynth.trainers.unified_dataset import UnifiedDataset, UnifiedDataset_my
from attribute_control.base import EmbeddingDelta, WanTextEncoderWithDelta, PromptCombinationDataset

# 添加必要的导入
import einops
from typing import List, Dict
from itertools import product
from pathlib import Path
#from attribute_control.prompt_utils import get_mask_regex
from attribute_control.read_config import *
from omegaconf import OmegaConf, DictConfig


class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="q,k,v,o,ffn.0,ffn.2", lora_rank=32, lora_checkpoint=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        embedding_delta_alpha=1.0,
        embedding_delta_lr=1e-4,
        # 添加learn_delta相关参数
        scale_batch_size=4,
        scale_range=(0.1, 5.0),
        randomize_scale_sign=True,
        num_frames=25,
        height=480,
        width=832,
        tokenizer_path=None,
    ):
        super().__init__()
        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, enable_fp8_training=False)
        pipeline_kwargs = {}
        if tokenizer_path is not None:
            pipeline_kwargs["tokenizer_config"] = ModelConfig(path=tokenizer_path)
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cpu",
            model_configs=model_configs,
            **pipeline_kwargs,
        )

        # 禁用LoRA，专注于embedding_delta训练
        print('trainable_models', trainable_models)
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model=None, lora_target_modules=None, lora_rank=None, lora_checkpoint=None,
            enable_fp8_training=False,
        )

        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        self.num_frames = int(num_frames)
        if self.num_frames < 1:
            raise ValueError("num_frames must be positive")
        self.height = int(height)
        self.width = int(width)
        if self.height < 1 or self.width < 1:
            raise ValueError("height and width must be positive")

        # 创建并集成EmbeddingDelta
        self.use_embedding_delta = True
        self.embedding_delta = None
        if self.use_embedding_delta and hasattr(self.pipe, 'text_encoder') and self.pipe.text_encoder is not None:
            embedding_dim = self.pipe.text_encoder.dim
            self.embedding_delta = EmbeddingDelta(dim=embedding_dim)
            self.embedding_delta.to(self.pipe.device)
            self.pipe.text_encoder.embedding_delta = self.embedding_delta
            self.embedding_delta_alpha = embedding_delta_alpha
            self.embedding_delta_lr = embedding_delta_lr

            for p in self.embedding_delta.parameters():
                p.requires_grad = True

        self.pipe.text_encoder.use_embedding_delta = self.use_embedding_delta
        self.pipe.text_encoder.is_train = True
        
        # 添加learn_delta相关参数
        self.pipe.scale_batch_size = scale_batch_size
        self.pipe.scale_range = scale_range
        self.pipe.scale_min, self.pipe.scale_max = scale_range
        self.pipe.randomize_scale_sign = randomize_scale_sign
        self.pipe.batch_size = 1

    def trainable_modules(self):
        # 获取基础的可训练参数
        base_params = list(super().trainable_modules())
        
        # 添加 embedding_delta 的参数
        if hasattr(self, 'embedding_delta') and self.embedding_delta is not None:
            for param in self.embedding_delta.parameters():
                param.requires_grad = True
            base_params.extend(self.embedding_delta.parameters())
        
        return base_params

    def forward_preprocess(self, data):
        # 基础预处理逻辑保持不变
        # print('data',data.keys())
        # print('data')

        # 处理文本1:
        inputs_posi = {"prompt": data["prompt_target"]}
        inputs_nega = {}  
        # 处理文本2&3:
        inputs_posi_positive = {"prompt": data["prompt_positive"]}   
        inputs_posi_negative = {"prompt": data["prompt_negative"]}   
        # CFG-unsensitive parameters
        inputs_shared = {
            #"input_video": data["video"],
            "height": self.height,
            "width": self.width,
            "num_frames": self.num_frames, #len(data["video"]),
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }

        # Extra inputs
        for extra_input in self.extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                inputs_shared[extra_input] = data[extra_input][0]
            else:
                inputs_shared[extra_input] = data[extra_input]
        
        # 处理tokenwise_mask（如果存在）
        # if "tokenwise_mask" in data:
        #     inputs_posi["tokenwise_mask"] = data["tokenwise_mask"]

        self.pipe.text_encoder.token_delta_mask = None
        self.pipe.text_encoder.pattern_target = data["pattern_target"]
        # Pipeline units processing
        for unit in self.pipe.units:
            inputs_shared_target, inputs_posi_target, inputs_nega_target = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi, inputs_nega)
            inputs_shared_positive, inputs_posi_positive, inputs_nega_positive = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi_positive, inputs_nega)
            inputs_shared_negative, inputs_posi_negative, inputs_nega_negative = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi_negative, inputs_nega)

        #print('inputs_shared--',inputs_shared.keys())
        #print('inputs_posi--',inputs_posi.keys())
        #quit()
        
        # # 处理learn_delta所需的字段
        # if "prompt_positive" in data:
        #     inputs_posi["prompt_positive"] = data["prompt_positive"]
        # if "prompt_negative" in data:
        #     inputs_nega["prompt_negative"] = data["prompt_negative"]
        # if "pattern_target" in data:
        #     inputs_posi["pattern_target"] = data["pattern_target"]
        
        # # Pipeline units processing
        # for unit in self.pipe.units:
        #     inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi, inputs_nega)
        
        # 合并所有输入
        result_target = {**inputs_shared_target, **inputs_posi_target}
        if inputs_nega:
            result_target["inputs_nega"] = inputs_nega_target
        result_positive = {**inputs_shared_positive, **inputs_posi_positive}
        if inputs_nega:
            result_positive["inputs_nega"] = inputs_nega_positive
        result_negative = {**inputs_shared_negative, **inputs_posi_negative}
        if inputs_nega:
            result_negative["inputs_nega"] = inputs_nega_negative

        
        
        return result_target, result_positive, result_negative


    def forward(self, data, inputs=None):
        if inputs is None: inputs_target, inputs_positive, inputs_negative = self.forward_preprocess(data)
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models} # self.pipe.in_iteration_models：训练时需要前向的子模型名列表（例如 dit, text_encoder, vae…）
        loss = self.pipe.training_loss_delta(inputs_target, inputs_positive, inputs_negative, **models) # 核心训练模块 ！ ！   # /mnt/bn/fufengy-lf/codes/DiffSynth-Studio/diffsynth/pipelines/wan_video_new.py 中定义
        return loss
    
    # def forward(self, data, inputs=None):
    #     if inputs is None:
    #         inputs = self.forward_preprocess(data)

    #     print('data', data)
        
    #     # 检查是否有正负提示词和目标模式（learn_delta模式）
    #     if "prompt_positive" in data and "prompt_negative" in data and "pattern_target" in data:
    #         return self.forward_learn_delta(data, inputs)
    #     else:
    #         # 原始训练逻辑
    #         models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
    #         return self.pipe.training_loss(**models, **inputs)
    
    def forward_learn_delta(self, data, inputs):
        # 实现learn_delta.py中的损失计算逻辑
        batch_size = 1  # 假设批次大小为1
        device = self.pipe.device
        
        # 准备提示词
        prompt_target = data["prompt_target"] if "prompt_target" in data else data["prompt"]
        prompt_positive = data["prompt_positive"]
        prompt_negative = data["prompt_negative"]
        pattern_target = data["pattern_target"]
        
        # 生成随机时间步
        t_relative = torch.rand((batch_size,), device=device)
        
        # 获取x_t（使用目标提示词）
        with torch.no_grad():
            # 修改pipe以支持cutoff_after_relative参数
            if hasattr(self.pipe, 'sample_with_t'):
                x_t = self.pipe.sample_with_t(
                    prompt=prompt_target,
                    cutoff_after_relative=float(t_relative.item()),
                    guidance_scale=1.0,
                    output_type='latent'
                )
            else:
                # 如果没有sample_with_t方法，使用原始sample方法并修改
                # 这里需要根据实际的pipe实现调整
                x_t = self.pipe.sample(
                    prompt=prompt_target,
                    guidance_scale=1.0,
                    output_type='latent'
                )
        
        # 预测不同提示词的噪声
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        
        with torch.no_grad():
            # 预测正提示词、目标提示词和负提示词的噪声
            eps_p = self.pipe.predict_eps(prompt=prompt_positive, latents=x_t, timesteps=t_relative)
            eps_t = self.pipe.predict_eps(prompt=prompt_target, latents=x_t, timesteps=t_relative)
            eps_n = self.pipe.predict_eps(prompt=prompt_negative, latents=x_t, timesteps=t_relative)
        
        # 扩展x_t以支持scale_batch_size
        x_t = x_t.unsqueeze(0).expand(self.scale_batch_size, -1, -1, -1, -1)
        
        # 生成随机scale值
        scale_min, scale_max = self.scale_range
        if self.randomize_scale_sign:
            scale = ((torch.rand((self.scale_batch_size, batch_size), device=device) > 0.5).float() * 2 - 1) * \
                    ((scale_max - scale_min) * torch.rand((self.scale_batch_size, batch_size), device=device) + scale_min)
        else:
            scale = ((scale_max - scale_min) * torch.rand((self.scale_batch_size, batch_size), device=device) + scale_min)
        
        # 移至CPU用于掩码计算
        scale_cpu = scale.cpu()
        
        # 计算目标eps
        eps_target = eps_t + scale.view(self.scale_batch_size, batch_size, 1, 1, 1) * (eps_p - eps_n)
        
        # 应用delta并计算预测的eps
        modified_prompts = []
        for i_p in range(batch_size):
            for i_s in range(self.scale_batch_size):
                # 获取掩码
                mask = get_mask_regex(prompt_target, pattern_target)
                # 应用delta到提示词嵌入
                modified_prompts.append({
                    "prompt": prompt_target,
                    "tokenwise_mask": mask,
                    "scale": scale_cpu[i_s, i_p].item()
                })
        
        # 预测应用delta后的噪声
        eps_delta = self.pipe.predict_eps(
            prompts=modified_prompts,
            latents=einops.rearrange(x_t, 'b_e b c h w -> (b_e b) c h w').detach(),
            timesteps=t_relative.unsqueeze(0).expand(self.scale_batch_size, -1).flatten()
        ).view(*x_t.shape)
        
        # 计算MSE损失
        loss = torch.nn.functional.mse_loss(eps_delta, eps_target.detach())
        
        return loss

# 修改main函数
def main():
    parser = wan_parser()
        
    # 添加EmbeddingDelta特定参数
    parser.add_argument("--embedding_delta_alpha", type=float, default=1.0, help="EmbeddingDelta的alpha缩放因子")
    parser.add_argument("--embedding_delta_lr", type=float, default=1e-4, help="EmbeddingDelta参数的学习率")
    
    # 添加learn_delta相关参数
    parser.add_argument("--scale_batch_size", type=int, default=4, help="缩放批量大小")
    parser.add_argument("--scale_range", type=float, nargs=2, default=[0.1, 5.0], help="缩放范围")
    parser.add_argument("--randomize_scale_sign", type=bool, default=True, help="是否随机化缩放符号")
    parser.add_argument("--prompts_file", type=str, default=None, help="包含正负提示词的JSON文件")
    parser.add_argument("--prefixes", type=str, default=None, help="提示词前缀列表，逗号分隔")
    
    # 修改LoRA相关参数默认值为None，禁用LoRA
    parser.set_defaults(
        lora_base_model=None,
        lora_target_modules=None,
        lora_rank=None,
        lora_checkpoint=None,
        trainable_models=""
    )

    args = parser.parse_args()

    print('args.dataset_metadata_path',args.dataset_metadata_path)
    
    # 加载提示词数据（如果提供）
    if True: #args.prompts_file and os.path.exists(args.prompts_file):
        cfg: DictConfig = OmegaConf.load(args.dataset_metadata_path)
        
        # 创建自定义数据集
        dataset = PromptCombinationDataset(cfg.prompts, cfg.prefixes)
    else:
        # 使用原始数据集
        dataset = UnifiedDataset(
            base_path=args.dataset_base_path,
            metadata_path=args.dataset_metadata_path,
            repeat=args.dataset_repeat,
            data_file_keys=args.data_file_keys.split(","),
            main_data_operator=UnifiedDataset.default_video_operator(
                base_path=args.dataset_base_path,
                max_pixels=args.max_pixels,
                height=args.height,
                width=args.width,
                height_division_factor=16,
                width_division_factor=16,
                num_frames=args.num_frames,
                time_division_factor=4,
                time_division_remainder=1,
            ),
        )
    
    # 创建模型
    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        embedding_delta_alpha=args.embedding_delta_alpha,
        embedding_delta_lr=args.embedding_delta_lr,
        # 添加learn_delta参数
        scale_batch_size=args.scale_batch_size,
        scale_range=tuple(args.scale_range),
        randomize_scale_sign=args.randomize_scale_sign,
    )
    
    # 创建模型记录器
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt
    )

    # 启动训练任务
    time_start = time.time()
    launch_training_task(
        dataset, 
        model, 
        model_logger, 
        args=args,
        # 对于learn_delta模式，增加梯度累积步数
        gradient_accumulation_steps=10 if args.prompts_file else args.gradient_accumulation_steps
    )
    time_end = time.time()
    print("训练时间:", time_end - time_start)

if __name__ == "__main__":
    main()