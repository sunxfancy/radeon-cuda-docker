Source [NBAssembler b9a4e95](https://github.com/QianyanTech/NBAssembler/tree/b9a4e95f02c019d046dbd28a88effed74b57cc15/nbas), MIT.
Local changes in elf.py recognize SHT_CUDA_CALLGRAPH (0x70000001) and
SHF_INFO_LINK (0x40) observed in CUDA 12.9 ELF files. Keep assertions enabled.
The upstream assembler supports embedded Python. Use only trusted inputs.
kernel.py separates the KPARAM_INFO space bits from log alignment for Clang 64-bit pointer parameters.
