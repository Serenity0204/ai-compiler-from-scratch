// Gives every instruction to the queue of its engine, and lets it start when everything that it
// waits for is finished.
module dispatch #(
    parameter int QUEUE = 4  // instructions that can wait in front of each engine; a power of two
) (
    input  logic                   clk,
    input  logic                   rst,
    input  logic                   start,
    input  logic [15:0]            position,
    input  logic                   in_valid,
    output logic                   in_ready,
    input  logic [15:0][31:0]      in,
    // The three engines: 0 = DMA, 1 = MXU, 2 = VPU
    output logic [2:0]             go_valid,
    input  logic [2:0]             go_ready,
    output logic [2:0][15:0][31:0] go,
    input  logic [2:0]             done,
    output logic [15:0]            finished  // instructions, all engines together
);
  localparam logic [7:0] STORE = 8'd1, CONV = 8'd2, SOFTMAX = 8'd7;  // Opcode in isa.h

  // ---- First step: multiply the position. Second step: add it, choose the queue.
  logic              have, multiplied;
  logic [15:0][31:0] instr, moved;
  logic [31:0]       product;
  logic [ 7:0]       op;
  logic [ 2:0]       engine, queue_ready;
  assign op       = instr[0][7:0];
  assign engine   = op <= STORE ? 3'b001 : op == CONV ? 3'b010 : 3'b100;
  assign in_ready = !have;
  always_comb begin
    moved = instr;
    if (op <= STORE) moved[12] = instr[12] + product;                      // the address in the DRAM
    if (op == SOFTMAX) moved[2][31:16] = instr[2][31:16] + position;       // the number of valid inputs
  end

  logic leave;
  assign leave = have && multiplied && (engine & queue_ready) != 0;
  always_ff @(posedge clk) begin
    if (rst) {have, multiplied} <= '0;
    else if (leave) {have, multiplied} <= '0;
    else if (in_valid && in_ready) {have, multiplied} <= 2'b10;
    else multiplied <= have;
    if (in_valid && in_ready) instr <= in;
    product <= instr[11][31:16] * position;
  end

  // ---- The queues. The first instruction of each one looks at the three counters.
  logic [2:0][15:0] count;  // finished instructions of every engine
  for (genvar e = 0; e < 3; e++) begin : g_engine
    logic             first_valid;
    logic [47:0]      waits;  // for the DMA, the MXU, the VPU
    logic [2:0]       fulfilled;
    stream_fifo #(.WIDTH(512), .DEPTH(QUEUE)) queue (
        .clk, .rst, .in_valid(leave && engine[e]), .in_ready(queue_ready[e]), .in_data(moved),
        .out_valid(first_valid), .out_ready(go_valid[e] && go_ready[e]), .out_data(go[e])
    );
    assign waits = {go[e][2][15:0], go[e][1]};
    for (genvar other = 0; other < 3; other++) begin : g_wait
      assign fulfilled[other] = count[other] >= waits[16*other+:16];
    end
    assign go_valid[e] = first_valid && (&fulfilled);

    always_ff @(posedge clk) begin
      if (rst || start) count[e] <= '0;
      else if (done[e]) count[e] <= count[e] + 16'd1;
    end
  end
  assign finished = count[0] + count[1] + count[2];
endmodule
