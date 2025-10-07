# Fixed 32 FDI classes (11..48)
FDI_CLASSES = [
    11,12,13,14,15,16,17,18,
    21,22,23,24,25,26,27,28,
    31,32,33,34,35,36,37,38,
    41,42,43,44,45,46,47,48,
]
FDI_TO_IDX = {f:i for i,f in enumerate(FDI_CLASSES)}
IDX_TO_FDI = {i:f for f,i in FDI_TO_IDX.items()}

# Sequences per jaw (for later numbering; not used by the trainer itself)
UPPER_SEQ = [18,17,16,15,14,13,12,11, 21,22,23,24,25,26,27,28]
LOWER_SEQ = [48,47,46,45,44,43,42,41, 31,32,33,34,35,36,37,38]