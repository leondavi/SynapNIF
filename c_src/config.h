#ifndef SYNAPNIF_CONFIG_H
#define SYNAPNIF_CONFIG_H

// Enable PyTorch support by default
#define USE_PYTORCH

// Enable ONNX Runtime support by default
// Note: USE_ONNX is also defined via compiler flags
#ifndef USE_ONNX
#define USE_ONNX
#endif

#endif // SYNAPNIF_CONFIG_H
