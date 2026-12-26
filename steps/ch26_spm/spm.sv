// The scratchpad: several banks, and an arbiter that lets many users work at the same time.
//
// A request reads or writes 1 to 16 bytes at any address. Line n (16 bytes) is in bank n % BANKS,
// so a request that crosses the end of a line needs two neighboring banks, and never the same twice.
// What was read arrives exactly one cycle after the request was accepted.
module spm #(
    parameter int PORTS = 7,
    parameter int BANKS = 4,      // a power of two, at least 2
    parameter int BYTES = 32768,
    parameter bit TURNS = 1
) (
    input  logic                                clk,
    input  logic                                rst,
    input  logic [PORTS-1:0]                    req_valid,
    output logic [PORTS-1:0]                    req_ready,
    input  logic [PORTS-1:0]                    req_write,
    input  logic [PORTS-1:0][$clog2(BYTES)-1:0] req_addr,
    input  logic [PORTS-1:0][              4:0] req_len,   // 1 .. 16
    input  logic [PORTS-1:0][            127:0] req_data,
    output logic [PORTS-1:0]                    rsp_valid,
    output logic [PORTS-1:0][            127:0] rsp_data   // bytes after `len` are 0
);
  localparam int LINE_BITS = $clog2(BYTES) - 4;
  localparam int BANK_BITS = $clog2(BANKS);
  localparam int ROW_BITS  = LINE_BITS - BANK_BITS;

  // ---- What does every port need?
  logic [PORTS-1:0][LINE_BITS-1:0] line;           // the first line of the request
  logic [PORTS-1:0][LINE_BITS-1:0] next;           // the one after it
  logic [PORTS-1:0][         31:0] bytes;          // which bytes of these two lines
  logic [PORTS-1:0][        127:0] turned;         // the data, moved to its place in a line
  logic [PORTS-1:0][    BANKS-1:0] in_line, in_next;  // which bank holds them
  logic [PORTS-1:0][    BANKS-1:0] need;

  for (genvar p = 0; p < PORTS; p++) begin : g_request
    logic [3:0] offset;
    assign offset     = req_addr[p][3:0];
    assign line[p]    = req_addr[p][4+:LINE_BITS];
    assign next[p]    = line[p] + 1'b1;
    assign bytes[p]   = ((32'd1 << req_len[p]) - 32'd1) << offset;
    assign turned[p]  = 128'({req_data[p], req_data[p]} >> (8 * (5'd16 - 5'(offset))));
    assign in_line[p] = BANKS'(1) << line[p][BANK_BITS-1:0];
    assign in_next[p] = bytes[p][31:16] != 0 ? BANKS'(1) << next[p][BANK_BITS-1:0] : '0;
    assign need[p]    = in_line[p] | in_next[p];
  end

  arbiter #(.PORTS(PORTS), .BANKS(BANKS), .TURNS(TURNS)) who (
      .clk, .rst, .want(req_valid), .need, .grant(req_ready)
  );

  // ---- The banks. At most one port was granted for each of them.
  logic [BANKS-1:0][127:0] bank_out;

  for (genvar b = 0; b < BANKS; b++) begin : g_bank
    logic                enable, write;
    logic [ROW_BITS-1:0] row;
    logic [        15:0] mask;
    logic [       127:0] in;

    always_comb begin
      enable = 1'b0;
      write  = 1'b0;
      row    = '0;
      mask   = '0;
      in     = '0;
      for (int p = 0; p < PORTS; p++) begin
        if (req_ready[p] && need[p][b]) begin
          enable = 1'b1;
          write  = req_write[p];
          row    = in_line[p][b] ? line[p][BANK_BITS+:ROW_BITS] : next[p][BANK_BITS+:ROW_BITS];
          mask   = in_line[p][b] ? bytes[p][15:0] : bytes[p][31:16];
          in     = turned[p];
        end
      end
    end

    sram #(.WORDS(1 << ROW_BITS), .BYTES(16)) memory (
        .clk, .enable, .write, .address(row), .mask, .in, .out(bank_out[b])
    );
  end

  // ---- One cycle later: collect the bytes from the two banks and turn them back.
  for (genvar p = 0; p < PORTS; p++) begin : g_response
    logic [          3:0] offset;
    logic [          4:0] len;
    logic [BANK_BITS-1:0] bank, bank_after;
    logic [        255:0] two_lines;
    logic [        127:0] wanted;

    always_ff @(posedge clk) begin
      rsp_valid[p] <= req_valid[p] && req_ready[p] && !req_write[p] && !rst;
      offset       <= req_addr[p][3:0];
      len          <= req_len[p];
      bank         <= line[p][BANK_BITS-1:0];
    end

    assign bank_after = bank + 1'b1;
    assign two_lines  = {bank_out[bank_after], bank_out[bank]};
    assign wanted     = 128'(two_lines >> (8 * offset));
    for (genvar i = 0; i < 16; i++) begin : g_byte
      assign rsp_data[p][8*i+:8] = 5'(i) < len ? wanted[8*i+:8] : 8'd0;
    end
  end
endmodule
