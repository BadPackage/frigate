/**
 * Detection hardware as reported by GET /api/hardware/probe.
 *
 * Two NVIDIA GPUs exercise the per-unit checkboxes and the unlimited
 * detector-count dropdown, alongside the CPU fallback.
 */
export const DETECTION_HARDWARE = [
  {
    key: "onnx:nvidia",
    detector: "onnx",
    name: "NVIDIA GPU",
    units: [
      { device: "onnx:0", label: "NVIDIA GeForce RTX 4060" },
      { device: "onnx:1", label: "NVIDIA GeForce RTX 3060" },
    ],
    count: 2,
    unlimited: true,
  },
  {
    key: "cpu",
    detector: "onnx",
    name: "CPU",
    units: [{ device: "onnx:CPU", label: "CPU" }],
    count: 1,
    unlimited: true,
  },
];
