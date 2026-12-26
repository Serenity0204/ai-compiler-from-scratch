// max(x, 0) in hardware: no clock, no memory. y follows x all the time.
module relu (
    input  logic signed [7:0] x,
    output logic signed [7:0] y
);
  assign y = x[7] ? 8'sd0 : x;  // bit 7 is the sign: 1 means negative
endmodule
