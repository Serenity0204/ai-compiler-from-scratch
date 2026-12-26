// The whole chip.
//
//   CPU  --AXI4-Lite--> registers --> fetch --> dispatch --> DMA, MXU, VPU
//   DRAM <----AXI4----> fetch and DMA                         |    |    |
//                                                             scratchpad
module tinynpu #(
    parameter int QUEUE = 4,
    parameter int BANKS = 4,
    parameter bit NONLINEAR = 1,  // chapter 31: lookup, softmax and LayerNorm
    parameter int LANES = 4       // ... so many numbers per cycle
) (
    input  logic        clk,
    input  logic        rst,
    // AXI4-Lite for the CPU: the chip answers.
    input  logic        cpu_aw_valid,
    output logic        cpu_aw_ready,
    input  logic [ 5:0] cpu_aw_addr,
    input  logic        cpu_w_valid,
    output logic        cpu_w_ready,
    input  logic [31:0] cpu_w_data,
    output logic        cpu_b_valid,
    input  logic        cpu_b_ready,
    input  logic        cpu_ar_valid,
    output logic        cpu_ar_ready,
    input  logic [ 5:0] cpu_ar_addr,
    output logic        cpu_r_valid,
    input  logic        cpu_r_ready,
    output logic [31:0] cpu_r_data,
    // AXI4 for the DRAM: the chip asks.
    output logic        ar_valid,
    input  logic        ar_ready,
    output logic        ar_id,         // who is asking: 0 = DMA, 1 = fetch
    output logic [31:0] ar_addr,
    output logic [ 7:0] ar_len,
    input  logic        r_valid,
    output logic        r_ready,
    input  logic        r_id,          // whose answer this is
    input  logic [63:0] r_data,
    input  logic [ 1:0] r_resp,
    input  logic        r_last,
    output logic        aw_valid,
    input  logic        aw_ready,
    output logic [31:0] aw_addr,
    output logic [ 7:0] aw_len,
    output logic        w_valid,
    input  logic        w_ready,
    output logic [63:0] w_data,
    output logic [ 7:0] w_strb,
    output logic        w_last,
    input  logic        b_valid,
    output logic        b_ready,
    input  logic [ 1:0] b_resp,
    // For measurements: an engine takes an instruction, an engine has finished one.
    output logic [ 2:0] trace_start,
    output logic [ 2:0] trace_done
);
  // ---- Registers, instructions
  logic              start, finished, error;
  logic [31:0]       program_address;
  logic [15:0]       count, position, finished_count;
  logic              running;
  logic [ 2:0]       busy;
  registers cpu_side (
      .clk, .rst,
      .aw_valid(cpu_aw_valid), .aw_ready(cpu_aw_ready), .aw_addr(cpu_aw_addr),
      .w_valid(cpu_w_valid), .w_ready(cpu_w_ready), .w_data(cpu_w_data),
      .b_valid(cpu_b_valid), .b_ready(cpu_b_ready),
      .ar_valid(cpu_ar_valid), .ar_ready(cpu_ar_ready), .ar_addr(cpu_ar_addr),
      .r_valid(cpu_r_valid), .r_ready(cpu_r_ready), .r_data(cpu_r_data),
      .start, .program_address, .count, .position, .finished, .error, .busy
  );

  logic              fetch_ar_valid, fetch_ar_ready, fetch_r_ready, instr_valid, instr_ready;
  logic [31:0]       fetch_ar_addr;
  logic [15:0][31:0] instr;
  fetch instructions (
      .clk, .rst, .start, .program_address, .count,
      .ar_valid(fetch_ar_valid), .ar_ready(fetch_ar_ready), .ar_addr(fetch_ar_addr),
      .r_valid(r_valid && r_id), .r_ready(fetch_r_ready), .r_data,
      .out_valid(instr_valid), .out_ready(instr_ready), .out(instr)
  );

  logic [2:0]             go_valid, go_ready, done;
  logic [2:0][15:0][31:0] go;
  dispatch #(.QUEUE(QUEUE)) queues (
      .clk, .rst, .start, .position, .in_valid(instr_valid), .in_ready(instr_ready), .in(instr),
      .go_valid, .go_ready, .go, .done, .finished(finished_count)
  );
  assign busy        = ~go_ready;  // an engine is ready for the next instruction when it has nothing to do
  assign trace_start = go_valid & go_ready;
  assign trace_done  = done;

  always_ff @(posedge clk) begin
    if (rst) running <= 1'b0;
    else if (start) running <= 1'b1;
    else if (finished) running <= 1'b0;
  end
  assign finished = running && !start && finished_count == count;

  // ---- The scratchpad and its 7 users: MXU 0 to 2, VPU 3 to 5, DMA 6
  logic [6:0]        req_valid, req_ready, req_write, rsp_valid;
  logic [6:0][ 15:0] req_addr;
  logic [6:0][ 14:0] address;
  logic [6:0][  4:0] req_len;
  logic [6:0][127:0] req_data, rsp_data;
  for (genvar p = 0; p < 7; p++) begin : g_port
    assign address[p] = req_addr[p][14:0];
  end
  spm #(.PORTS(7), .BANKS(BANKS), .BYTES(32768)) scratchpad (
      .clk, .rst, .req_valid, .req_ready, .req_write, .req_addr(address), .req_len, .req_data, .rsp_valid, .rsp_data
  );

  // ---- The engines
  mxu matrix_unit (
      .clk, .rst, .in_valid(go_valid[1]), .in_ready(go_ready[1]), .in(go[1]), .done(done[1]),
      .req_valid(req_valid[2:0]), .req_ready(req_ready[2:0]), .req_write(req_write[2:0]), .req_addr(req_addr[2:0]),
      .req_len(req_len[2:0]), .req_data(req_data[2:0]), .rsp_valid(rsp_valid[2:0]), .rsp_data(rsp_data[2:0])
  );

  // Two circuits work for the third queue, one at a time. They share its three ports, so an answer
  // must go only to the one that is working.
  logic              for_nonlinear, vpu_ready, vpu_done, nonlinear_ready, nonlinear_done;
  logic [2:0]        v_valid, v_write;
  logic [2:0][ 15:0] v_addr;
  logic [2:0][  4:0] v_len;
  logic [2:0][127:0] v_data;
  logic [1:0]        n_valid, n_write;
  logic [1:0][ 15:0] n_addr;
  logic [1:0][  4:0] n_len;
  logic [1:0][127:0] n_data;
  assign for_nonlinear  = go[2][0][7:0] >= 8'd7;  // Opcode in isa.h
  assign go_ready[2]    = vpu_ready && nonlinear_ready;
  assign done[2]        = vpu_done || nonlinear_done;
  assign req_valid[5:3] = v_valid | {n_valid[1], 1'b0, n_valid[0]};
  assign req_write[5:3] = 3'b100;
  assign req_addr[5:3]  = nonlinear_ready ? v_addr : {n_addr[1], 16'd0, n_addr[0]};
  assign req_len[5:3]   = nonlinear_ready ? v_len : {n_len[1], 5'd0, n_len[0]};
  assign req_data[5:3]  = nonlinear_ready ? v_data : {n_data[1], 256'd0};

  vpu vector_unit (
      .clk, .rst, .in_valid(go_valid[2] && nonlinear_ready && !for_nonlinear), .in_ready(vpu_ready), .in(go[2]), .done(vpu_done),
      .req_valid(v_valid), .req_ready(req_ready[5:3]), .req_write(v_write), .req_addr(v_addr),
      .req_len(v_len), .req_data(v_data), .rsp_valid(rsp_valid[5:3] & {3{nonlinear_ready}}), .rsp_data(rsp_data[5:3])
  );
  if (NONLINEAR) begin : g_nonlinear
    nonlinear #(.LANES(LANES)) nonlinear_unit (
        .clk, .rst, .in_valid(go_valid[2] && vpu_ready && for_nonlinear), .in_ready(nonlinear_ready), .in(go[2]), .done(nonlinear_done),
        .req_valid(n_valid), .req_ready({req_ready[5], req_ready[3]}), .req_write(n_write), .req_addr(n_addr),
        .req_len(n_len), .req_data(n_data), .rsp_valid({1'b0, rsp_valid[3] && !nonlinear_ready}), .rsp_data({128'd0, rsp_data[3]})
    );
  end else begin : g_without
    assign {nonlinear_ready, nonlinear_done} = 2'b10;
    assign {n_valid, n_write, n_addr, n_len, n_data} = '0;
  end

  logic        dma_ar_valid, dma_ar_ready, dma_r_ready, dma_error;
  logic [31:0] dma_ar_addr;
  logic [ 7:0] dma_ar_len;
  dma data_mover (
      .clk, .rst, .in_valid(go_valid[0]), .in_ready(go_ready[0]), .in(go[0]), .done(done[0]), .error(dma_error),
      .req_valid(req_valid[6]), .req_ready(req_ready[6]), .req_write(req_write[6]), .req_addr(req_addr[6]),
      .req_len(req_len[6]), .req_data(req_data[6]), .rsp_valid(rsp_valid[6]), .rsp_data(rsp_data[6]),
      .ar_valid(dma_ar_valid), .ar_ready(dma_ar_ready), .ar_addr(dma_ar_addr), .ar_len(dma_ar_len),
      .r_valid(r_valid && !r_id), .r_ready(dma_r_ready), .r_data, .r_resp, .r_last,
      .aw_valid, .aw_ready, .aw_addr, .aw_len, .w_valid, .w_ready, .w_data, .w_strb, .w_last,
      .b_valid, .b_ready, .b_resp
  );

  // ---- Two users share the read channels. AXI does not allow to change a request that is waiting,
  // so the choice is kept until the DRAM has accepted it.
  logic chosen, keep, kept;
  assign chosen         = keep ? kept : fetch_ar_valid;  // instructions first: they are short
  assign ar_valid       = chosen ? fetch_ar_valid : dma_ar_valid;
  assign ar_id          = chosen;
  assign ar_addr        = chosen ? fetch_ar_addr : dma_ar_addr;
  assign ar_len         = chosen ? 8'd7 : dma_ar_len;
  assign fetch_ar_ready = chosen && ar_ready;
  assign dma_ar_ready   = !chosen && ar_ready;
  assign r_ready        = r_id ? fetch_r_ready : dma_r_ready;
  always_ff @(posedge clk) begin
    if (rst) keep <= 1'b0;
    else keep <= ar_valid && !ar_ready;
    kept <= chosen;
  end

  logic fetch_error;
  always_ff @(posedge clk) begin
    if (rst) fetch_error <= 1'b0;
    else if (r_valid && r_id && r_resp != 0) fetch_error <= 1'b1;
  end
  assign error = dma_error || fetch_error;

`ifndef SYNTHESIS
  axi_rules #(.WIDTH(41)) ar_rules (.clk, .rst, .valid(ar_valid), .ready(ar_ready), .data({ar_id, ar_len, ar_addr}));
`endif
endmodule
