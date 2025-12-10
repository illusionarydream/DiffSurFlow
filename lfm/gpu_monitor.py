import time
import threading
import pynvml
import json


class GPUMemoryMonitor:
    def __init__(self, device_id=0, interval=0.1, log_path="gpu_mem_log.json"):
        self.device_id = device_id
        self.interval = interval
        self.log_path = log_path
        self.stop_flag = False

        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)

        # 保存所有记录，最终 dump 成 JSON
        self.records = []

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_flag = True
        self.thread.join()

        # 停止后统一写入 JSON 文件
        with open(self.log_path, "w") as f:
            json.dump(self.records, f, indent=4)

    def _run(self):
        while not self.stop_flag:
            meminfo = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            ts = time.time()

            used_gb = meminfo.used / (1024**3)
            used_gb = round(used_gb, 2)  # 保留两位小数

            self.records.append({"time": ts, "memory_GB": used_gb})

            time.sleep(self.interval)
