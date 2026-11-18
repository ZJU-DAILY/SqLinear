"""Performance tracker for unified metrics collection."""

import json
import os
import time
from typing import Dict, Optional

import torch


class PerformanceTracker:
    """Unified performance metrics tracker.

    This class manages both global metrics (accumulated throughout training)
    and phase-specific metrics (collected during specific phases).

    Attributes:
        start_time: Timestamp when tracking started.
        end_time: Timestamp when tracking ended.
        total_samples_processed: Total number of samples processed.
        peak_gpu_memory_bytes: Peak GPU memory usage in bytes.

        training_time: Accumulated training time in seconds.
        training_samples: Number of samples processed during training.
        validation_time: Accumulated validation time in seconds.
        validation_samples: Number of samples processed during validation.
        testing_time: Accumulated testing time in seconds.
        testing_samples: Number of samples processed during testing.

        parameters: Model parameter count.
        flops: Model FLOPs.
    """

    def __init__(self):
        """Initialize performance tracker."""
        # Global metrics
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.total_samples_processed: int = 0
        self.peak_gpu_memory_bytes: int = 0

        # Phase-specific accumulators
        self.training_time: float = 0.0
        self.training_samples: int = 0
        self.validation_time: float = 0.0
        self.validation_samples: int = 0
        self.testing_time: float = 0.0
        self.testing_samples: int = 0

        # Batch-level latency (set after final test)
        self.test_latency_ms: Optional[float] = None

        # Model complexity (static)
        self.parameters: int = 0
        self.flops: Optional[float] = None
        self.batch_size: Optional[int] = None

    def start(self):
        """Start tracking performance metrics."""
        self.start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def stop(self):
        """Stop tracking and record end time."""
        self.end_time = time.time()
        # Get peak memory once at the end (torch.cuda.max_memory_allocated returns historical peak)
        if torch.cuda.is_available():
            self.peak_gpu_memory_bytes = torch.cuda.max_memory_allocated()

    def accumulate_training(self, samples: int, duration: float):
        """Accumulate training phase metrics.

        Args:
            samples: Number of samples processed in this epoch.
            duration: Time taken for this epoch in seconds.
        """
        self.training_samples += samples
        self.training_time += duration
        self.total_samples_processed += samples

    def accumulate_validation(self, samples: int, duration: float):
        """Accumulate validation phase metrics.

        Args:
            samples: Number of samples processed.
            duration: Time taken in seconds.
        """
        self.validation_samples += samples
        self.validation_time += duration

    def accumulate_testing(self, samples: int, duration: float):
        """Accumulate testing phase metrics.

        Args:
            samples: Number of samples processed.
            duration: Time taken in seconds.
        """
        self.testing_samples += samples
        self.testing_time += duration




    def get_runtime_seconds(self) -> float:
        """Get total runtime from start to stop.

        Returns:
            Total runtime in seconds.
        """
        if self.start_time is None or self.end_time is None:
            return 0.0
        return self.end_time - self.start_time

    def to_dict(self) -> Dict:
        """Convert tracked metrics to a flat dictionary for saving.

        Returns:
            Dictionary containing all performance metrics in a flat structure.
        """
        total_runtime = self.get_runtime_seconds()

        # Calculate speeds with safety checks
        training_speed = (
            round(self.training_samples / self.training_time, 2)
            if self.training_time > 0 else 0
        )
        inference_speed = (
            round(self.testing_samples / self.testing_time, 2)
            if self.testing_time > 0 else 0
        )

        return {
            'runtime_seconds': round(total_runtime, 2),
            'peak_gpu_memory_mb': round(
                self.peak_gpu_memory_bytes / (1024 ** 2), 2
            ),
            'batch_size': self.batch_size,
            'parameters': self.parameters,
            'flops': self.flops,
            'training_speed_samples_per_second': training_speed,
            'inference_speed_samples_per_second': inference_speed,
            'inference_latency_ms': self.test_latency_ms,
        }

    def save_to_file(self, save_dir: str, test_metrics_file: Optional[str] = None):
        """Save performance metrics to JSON file.

        Args:
            save_dir: Directory to save the performance stats file.
            test_metrics_file: Optional path to test_metrics.json to include prediction accuracy.
        """
        # Get base metrics
        perf_dict = self.to_dict()

        # Merge prediction accuracy as flat keys (e.g. mae, rmse, mape)
        if test_metrics_file and os.path.exists(test_metrics_file):
            try:
                with open(test_metrics_file, 'r') as f:
                    test_metrics = json.load(f)
                if 'overall' in test_metrics:
                    for k, v in test_metrics['overall'].items():
                        perf_dict[k.lower()] = v
            except Exception as e:
                print(f"Warning: Could not read test_metrics.json: {e}")

        # Save to file
        perf_file = os.path.join(save_dir, 'performance_stats.json')
        os.makedirs(save_dir, exist_ok=True)

        with open(perf_file, 'w') as f:
            json.dump(perf_dict, f, indent=2)

        return perf_file
