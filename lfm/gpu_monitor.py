import time
import threading
import subprocess
import json


class GPUMemoryMonitor:
    def __init__(self, device_id=0, interval=0.1, log_path="gpu_mem_log.json"):
        """
        device_id : int
            GPU index to monitor (0, 1, 2, ...)
        interval : float
            Time interval (seconds) between two measurements
        log_path : str
            Output JSON file path
        """
        self.device_id = device_id
        self.interval = interval
        self.log_path = log_path
        self.stop_flag = False

        # Store all memory records and write to JSON when finished
        self.records = []

    def start(self):
        """Start the monitoring thread."""
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop monitoring and write all collected data to the JSON file."""
        self.stop_flag = True
        self.thread.join()

        with open(self.log_path, "w") as f:
            json.dump(self.records, f, indent=4)

    def _run(self):
        """Internal loop executed by the background thread."""
        while not self.stop_flag:
            used_gb = self.query_gpu_memory()

            self.records.append({
                "time": time.time(),
                "memory_GB": used_gb
            })

            time.sleep(self.interval)

    def query_gpu_memory(self):
        """
        Query GPU memory using `nvidia-smi`.
        Returns the used memory (GB) for the specified device.
        """
        try:
            # Query memory.used (in MiB) for a specific GPU id
            result = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.device_id}",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits"
                ],
                encoding="utf-8"
            )

            used_mb = int(result.strip())
            used_gb = round(used_mb / 1024, 2)  # Convert to GB
            return used_gb

        except Exception as e:
            print("Error running nvidia-smi:", e)
            return -1
