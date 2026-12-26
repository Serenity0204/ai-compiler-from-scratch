// One lane of the nonlinear unit: a small table and a pipeline that multiplies. In every cycle a new
// number can go in. The pipeline never stops: nonlinear.sv sends only what has a place at the end.
//
//   cycle 0    x goes in, the table is read
//   cycle 3    `term`:   what softmax and LayerNorm add up
//   cycle 5    `square`: term * term
//   cycle 9    `out`:    the result
module nonlinear_lane (
    input  logic               clk,
    // Loading the table: 64 lines with 16 bytes.
    input  logic               load,
    input  logic [ 5:0]        load_line,
    input  logic [127:0]       load_data,
    // The number. All settings below stay the same while numbers are on their way.
    input  logic [ 7:0]        x,
    input  logic               active,      // 0: masked, or behind the end of the row
    input  logic [ 5:0]        channel,     // LayerNorm: the line of its constants
    input  logic               lookup,
    input  logic               norm,        // neither of them: softmax
    input  logic               adding,      // first pass over a row (term, square), or the last one (out)
    input  logic [ 7:0]        biggest,     // softmax
    input  logic [15:0]        n,           // LayerNorm
    input  logic signed [35:0] s1,
    input  logic [31:0]        factor,
    input  logic [ 5:0]        shift,       // after the multiplication with the factor
    output logic signed [31:0] term,
    output logic [63:0]        square,
    output logic [ 7:0]        out
);
  // ---- Cycle 0: the table. Lookup: 256 bytes. Softmax: 256 words. LayerNorm: {bias, shift, mult, weight}.
  logic [  7:0] place;  // counted in bytes or in words
  logic [127:0] line;
  assign place = lookup ? {!x[7], x[6:0]} : biggest - x;
  sram_two_ports #(.WORDS(64), .BYTES(16)) memory (
      .clk, .read(1'b1), .read_address(norm ? channel : lookup ? {2'b00, place[7:4]} : place[7:2]), .out(line),
      .write(load), .write_address(load_line), .in(load_data)
  );

  logic [3:0]        in_line;  // cycle 1
  logic signed [7:0] x1, x2;
  logic [2:0]        on;
  logic [31:0]       entry;    // cycle 2: a byte, exp(), or the weight
  always_ff @(posedge clk) begin
    in_line <= place[3:0];
    x1      <= x;
    x2      <= x1;
    on      <= {on[1:0], active};
    entry   <= norm ? line[31:0] : lookup ? 32'(line[8*in_line+:8]) : line[32*in_line[1:0]+:32];
  end

  // ---- Cycle 2: the weight. Cycle 3: the numbers for the large multiplication.
  logic signed [31:0] value;
  logic signed [35:0] a;
  logic signed [32:0] b;
  assign term = on[2] ? value : 32'sd0;
  always_ff @(posedge clk) begin
    value <= norm ? x2 * signed'(entry) : signed'(entry);
    a     <= norm && !adding ? signed'({20'd0, n}) * term - s1 : 36'(term);
    b     <= adding ? 33'(term) : signed'({1'b0, factor});
  end

  // ---- Cycle 4: multiply. Cycle 5: round.
  logic signed [63:0] product;
  logic signed [31:0] z;
  assign square = product;
  always_ff @(posedge clk) begin
    product <= a * b;
    z       <= 32'((product + (64'sd1 <<< (shift - 6'd1))) >>> shift);
  end

  // ---- Only LayerNorm: gain (cycle 6) and shift (cycle 7) of the channel.
  logic [6:2][69:0]   constants;  // {bias, shift, mult}; the index is the cycle
  logic signed [31:0] mult, bias;
  logic [ 5:0]        own_shift;
  logic signed [63:0] scaled;
  logic signed [55:0] shifted;
  logic signed [47:0] rounded;
  assign mult    = signed'(constants[6][31:0]);
  assign rounded = 48'((shifted + 56'sd128) >>> 8);
  always_ff @(posedge clk) begin
    constants         <= {constants[5:2], line[127:96], line[69:64], line[63:32]};
    scaled            <= z * mult;
    {bias, own_shift} <= constants[6][69:32];
    shifted           <= 56'((scaled + (64'sd1 <<< (own_shift - 6'd1))) >>> own_shift) + 56'(bias);
  end

  // ---- The results of the other two are ready earlier. They wait, so that all three take 9 cycles.
  logic [8:4][7:0] early;
  always_ff @(posedge clk) begin
    early    <= {early[7:4], term[7:0]};
    if (!lookup) early[7] <= z < 0 ? 8'd0 : z > 127 ? 8'd127 : z[7:0];
    if (!norm) out <= early[8];
    else out <= rounded < -128 ? 8'h80 : rounded > 127 ? 8'h7F : rounded[7:0];
  end
endmodule
