## 平台环境：
python 3.10.20 (main, Mar 11 2026, 17:46:40) [GCC 14.3.0]
torch 2.7.1+cu126
torch_cuda 12.6
cuda_available True
gpu NVIDIA H20
capability (9, 0)
Mon Apr 27 08:01:40 2026
NVIDIA-SMI 535.247.01 Driver Version: 535.247.01 CUDA Version: 126
GPU Name Persistence-M | Bus-Id Disp.A | Volatile Uncorr. ECC
Fan Temp Perf Pwr:Usage/Cap | Memory-Usage | GPU-Util Compute M. MIG M.
0 0.2xNVIDIA H20 Off | 00000000:1C:00.0 Off | 0
N/A 44C P0 271W / 500W | 0MiB / 19574MiB | 0% Default

## 平台环境变量
平台会提供评估过程中所需的目录（如评估数据集、输出结果等），并将它们以环境变量的形式传入容器中。你可以在脚本中读取这些变量。

| 变量名 | 描述 |
|--------|------|
| `USER_CACHE_PATH` | 用户缓存路径，配额为20GB。<br>该变量在训练和评估阶段均提供，允许你在这两个阶段之间共享文件。 |
| `MODEL_OUTPUT_PATH` | 模型输出路径。 |
| `EVAL_DATA_PATH` | 推理用测试数据目录路径。 |
| `EVAL_RESULT_PATH` | 中间结果与 `predictions.json` 的输出路径。 |
| `EVAL_INFER_PATH` | 用户上传的推理脚本文件所在目录。 |

## 如何获取 train / infer 阶段的统计数据
* train 阶段：
  * 写一个 run.sh 为调用点的脚本，在平台上完成计算，将结果保存到 USER_CACHE_PATH 中，然后读取刚刚保存的内容，通过 logging.info 输出，然后我会手动从 logging 中收集信息
  * 由于平台 logging 最多 1000 行，请尽量在一行输出中包含更多的信息
* eval 阶段
  * 写一个 infer.py 为调用点的脚本，在平台上完成计算，将结果保存在 USER_CACHE_PATH 中
  * 由于 eval 阶段不方便读取 logging，下面类似 train 阶段写一个 run.sh 为调用点的脚本读取刚才保存的内容，通过 logging 输出，最后我手动收集信息（可以参考 helpers/read_cache/ 中的实现）

## 如何使用 flash_attn
当前平台支持 flash_attn 库，只需要每次 train 任务在 run.sh 中写一行 `pip install "$USER_CACHE_PATH"/flash_attn-2.8.3+cu12torch2.7cxx11abiFALSE-cp310-cp310-linux_x86_64.whl -v` 即可；每次 infer 任务写一段类似下面的代码即可：
  ```python
  def install_local_whl():
    try:
        user_cache_path = os.environ.get("USER_CACHE_PATH")
        whl_name = "flash_attn-2.8.3+cu12torch2.7cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
        whl_path = os.path.join(user_cache_path, whl_name)
        result = subprocess.run(
            ["python", "-m", "pip", "install", whl_path, "-v"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )
        if result.returncode == 0:
            print("✅ Installation succeeded")
            return True
        else:
            print("❌ Installation failed")
            return False
    except Exception as e:
        print(f"⚠️ Installation error: {str(e)}")
        return False
  ```