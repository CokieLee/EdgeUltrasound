// SPI mode 0, 1.5 MHz with a 12 MHz system clock.
module flash_byte #(
    parameter integer HALF_PERIOD = 4
)(
    input wire clk, rst, start,
    input wire [7:0] tx,
    input wire miso,
    output reg sck, mosi, busy, done,
    output reg [7:0] rx
);
    reg [7:0] shifter;
    reg [2:0] bit_index;
    localparam integer DIVIDER_BITS = HALF_PERIOD > 1 ? $clog2(HALF_PERIOD) : 1;
    reg [DIVIDER_BITS-1:0] divider;

    always @(posedge clk) begin
        done<=0;
        if (rst) begin
            sck<=0; mosi<=0; busy<=0; rx<=0;
            bit_index<=0; divider<=0; shifter<=0;
        end else if (!busy) begin
            if (start) begin
                busy<=1; shifter<=tx; mosi<=tx[7];
                bit_index<=0; divider<=0;
            end
        end else begin
            divider<=divider+1'b1;
            if (divider==HALF_PERIOD-1) begin
                divider<=0;
                sck<=!sck;
                if (!sck) rx<={rx[6:0],miso};
                else if (bit_index==7) begin
                    busy<=0; done<=1;
                end else begin
                    bit_index<=bit_index+1'b1;
                    shifter<={shifter[6:0],1'b0};
                    mosi<=shifter[6];
                end
            end
        end
    end
endmodule
