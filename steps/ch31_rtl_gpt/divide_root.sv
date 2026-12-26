// The slow arithmetic, once per row: a division, or a square root and then a division.
//
//   softmax:   factor = 127 * 2^40 / sum
//   LayerNorm: variance = n * s2 - s1 * s1 + eps, times 4^k so that it has 61 or 62 bits,
//              factor = 2^61 / sqrt(variance)
//
// Both work like on paper: bring down the next digits, compare, subtract if it fits. In binary a
// digit is 0 or 1, so there is nothing to guess. One subtractor does both jobs.
module divide_root #(
    parameter int STEPS = 2  // bits of the result per cycle; 1, 2 or 4
) (
    input  logic               clk,
    input  logic               rst,
    input  logic               start,
    input  logic               norm,
    input  logic [31:0]        sum,    // softmax
    input  logic [15:0]        n,      // LayerNorm
    input  logic signed [35:0] s1,
    input  logic [63:0]        s2,
    input  logic [63:0]        eps,
    output logic               done,   // 1 for one cycle. factor and k stay until the next start
    output logic [31:0]        factor,
    output logic [ 4:0]        k
);
  typedef enum logic [2:0] {IDLE, MULTIPLY, SUBTRACT, SHIFT, ROOT, SWAP, DIVIDE} state_t;
  state_t      state;
  logic [ 5:0] left;               // steps of the state that is running now
  logic [63:0] product, square;
  logic [63:0] digits;             // the digits that were not brought down yet
  logic [33:0] rest;
  logic [31:0] divisor;

  // ---- SHIFT: try to multiply by 4^16, 4^8, 4^4, 4^2, 4^1. It is allowed if nothing falls out at the top.
  logic [4:0] jump;
  logic       allowed;
  assign jump    = 5'd1 << left[2:0];
  assign allowed = (digits >> (7'd62 - {1'b0, jump, 1'b0})) == 0;

  // ---- ROOT, DIVIDE: a few steps in one cycle.
  logic [63:0] next_digits;
  logic [33:0] next_rest;
  logic [31:0] next_factor;
  always_comb begin
    logic [33:0] wanted;
    logic        fits;
    next_digits = digits;
    next_rest   = rest;
    next_factor = factor;
    for (int i = 0; i < STEPS; i++) begin
      if (state == ROOT) begin
        next_rest   = {next_rest[31:0], next_digits[63:62]};
        next_digits = next_digits << 2;
        wanted      = {next_factor, 2'b01};  // (2r + 1)^2 - (2r)^2 = 4r + 1
      end else begin
        next_rest   = {next_rest[32:0], next_digits[63]};
        next_digits = next_digits << 1;
        wanted      = {2'b00, divisor};
      end
      fits = next_rest >= wanted;
      if (fits) next_rest = next_rest - wanted;
      next_factor = {next_factor[30:0], fits};
    end
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      state <= IDLE;
      done  <= 1'b0;
    end else begin
      done <= state == DIVIDE && left == 0;
      case (state)
        IDLE:     if (start) state <= norm ? MULTIPLY : SWAP;
        MULTIPLY: state <= SUBTRACT;
        SUBTRACT: state <= SHIFT;
        SHIFT:    if (left == 0) state <= ROOT;
        ROOT:     if (left == 0) state <= SWAP;
        SWAP:     state <= DIVIDE;
        DIVIDE:   if (left == 0) state <= IDLE;
        default:  state <= IDLE;
      endcase
    end

    left <= left - 6'd1;
    case (state)
      IDLE: if (start) factor <= sum;
      MULTIPLY: begin
        product <= 64'(n) * s2;
        square  <= 64'(64'(s1) * 64'(s1));
      end
      SUBTRACT: begin
        digits <= product - square + eps;
        k      <= '0;
        left   <= 6'd4;
      end
      SHIFT: begin
        if (allowed) begin
          digits <= digits << {jump, 1'b0};
          k      <= k + jump;
        end
        rest   <= '0;
        factor <= '0;
        if (left == 0) left <= 6'(32 / STEPS - 1);
      end
      SWAP: begin  // what was found becomes the divisor
        divisor <= factor;
        rest    <= norm ? 34'd1 << 29 : 34'd127 << 8;  // the number to divide, without its last 32 bits: they are 0
        digits  <= '0;
        left    <= 6'(32 / STEPS - 1);
      end
      default: begin
        digits <= next_digits;
        rest   <= next_rest;
        factor <= next_factor;
      end
    endcase
  end
endmodule
