// dma_driver.h - The DMA alone: the DRAM and the scratchpad are both C++.
#pragma once

#include "ch27_mxu/engine_driver.h"
#include "ch28_dma_axi/axi_dram.h"

namespace tnpu {

template <class Dma>
class DmaDriver : public EngineDriver<Dma> {
 public:
  DmaDriver(int spm_bytes, size_t dram_bytes, DramConfig config = DramConfig()) : EngineDriver<Dma>(1, spm_bytes), dram(dram_bytes, config) {
    this->before = [this] { dram.drive(this->engine); };
    this->after = [this] { dram.sample(this->engine); };
  }

  AxiDram dram;
};

inline Instr dma_instr(Opcode op, int dram, int spm, int rows, int row_bytes, int dram_stride) {
  Instr in;
  in.op = op;
  in.dram = dram;
  (op == Opcode::DmaLoad ? in.dst : in.src) = spm;
  in.rows = rows;
  in.row_bytes = row_bytes;
  in.dram_stride = dram_stride;
  return in;
}

}  // namespace tnpu
