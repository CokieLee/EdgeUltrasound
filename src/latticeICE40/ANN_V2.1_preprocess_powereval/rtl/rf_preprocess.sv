// Input order: event, channel, sample. Output addresses use time-bin, feature order.
module rf_preprocess (
    input wire clk, rst, start, check_crc,
    input wire byte_valid,
    input wire [7:0] byte_data,
    output wire byte_ready,
    output wire token_we,
    output wire [9:0] token_waddr,
    output reg [15:0] token_data,
    output reg done,
    output reg [15:0] token_crc
);
    // 81.0234375 = 10371/128. Pooling divides each sum by 128.
    localparam [13:0] GAIN_NUMERATOR = 14'd10371;
    localparam [15:0] SATURATION_SUM = 16'd51855;
    localparam [3:0] IDLE=0, SAMPLES=1, FETCH=2, LOAD=3, DIVIDE=4,
                     ROUND=5, EMIT=6, CRC_HIGH=7;
    reg [3:0] state, output_bin;
    reg [2:0] channel_in_group;
    reg [5:0] feature;
    reg [7:0] sample_index, low_byte;
    reg high_byte;
    reg [4:0] divide_step;
    reg [27:0] dividend_quotient;
    reg [13:0] remainder;

    (* ram_style = "block" *) reg [15:0] sums [0:15];
    reg [15:0] sum_read;
    wire [3:0] sum_addr = state == SAMPLES ? sample_index[7:4] : output_bin;
    wire [15:0] sample_word = {byte_data, low_byte};
    // Unsigned magnitude also represents abs(-32768).
    wire [15:0] magnitude = sample_word[15] ? (~sample_word + 16'd1) : sample_word;
    wire first_sample_in_bin = channel_in_group == 0 && sample_index[3:0] == 0;
    wire [16:0] extended_sum = {1'b0, magnitude} +
        (first_sample_in_bin ? 17'd0 : {1'b0, sum_read});

    always @(posedge clk) begin
        sum_read <= sums[sum_addr];
        if (state == SAMPLES && byte_valid && high_byte)
            sums[sum_addr] <= extended_sum >= {1'b0, SATURATION_SUM} ?
                SATURATION_SUM : extended_sum[15:0];
    end

    wire [14:0] shifted_remainder = {remainder, dividend_quotient[27]};
    wire [14:0] reduced_remainder = shifted_remainder - {1'b0, GAIN_NUMERATOR};
    wire quotient_bit = !reduced_remainder[14];
    wire [15:0] quotient = dividend_quotient[15:0];

    // Reproduce float32 division followed by rounding to Q12. A real quotient
    // within half a float32 ULP of its half-integer rounds to an exact tie.
    // The comparison uses abs(2*remainder - 10371) in integer units.
    wire [14:0] twice_remainder = {remainder, 1'b0};
    wire round_up = twice_remainder > {1'b0, GAIN_NUMERATOR};
    wire [14:0] midpoint_gap = round_up ?
        twice_remainder - {1'b0, GAIN_NUMERATOR} :
        {1'b0, GAIN_NUMERATOR} - twice_remainder;
    wire [4:0] float_tolerance = quotient[14] ? 5'd20 : quotient[13] ? 5'd10 :
        quotient[12] ? 5'd5 : quotient[11] ? 5'd2 : quotient[10] ? 5'd1 : 5'd0;
    wire increment = midpoint_gap <= {10'd0, float_tolerance} ? quotient[0] : round_up;

    assign byte_ready = state == SAMPLES;
    assign token_we = state == EMIT;
    assign token_waddr = {output_bin, feature};

    function automatic [15:0] crc_byte(input [15:0] previous, input [7:0] data);
        reg [15:0] next_crc;
        integer i;
        begin
            next_crc = previous ^ {data, 8'b0};
            for (i=0; i<8; i=i+1)
                next_crc = (next_crc << 1) ^ (next_crc[15] ? 16'h1021 : 16'h0000);
            crc_byte = next_crc;
        end
    endfunction
    wire [7:0] crc_input = state == EMIT ? token_data[7:0] : token_data[15:8];

    always @(posedge clk) begin
        done <= 0;
        if (rst || start) begin
            state <= rst ? IDLE : SAMPLES;
            output_bin <= 0; channel_in_group <= 0; feature <= 0;
            sample_index <= 0; low_byte <= 0; high_byte <= 0;
            divide_step <= 0; dividend_quotient <= 0; remainder <= 0;
            token_data <= 0; token_crc <= 16'hffff;
        end else case (state)
            SAMPLES: if (byte_valid) begin
                high_byte <= !high_byte;
                if (!high_byte) low_byte <= byte_data;
                else if (sample_index == 249) begin
                    sample_index <= 0;
                    channel_in_group <= channel_in_group + 1'b1;
                    if (channel_in_group == 7) begin
                        output_bin <= 0; state <= FETCH;
                    end
                end else sample_index <= sample_index + 1'b1;
            end
            FETCH: state <= LOAD;
            LOAD: begin
                dividend_quotient <= {sum_read, 12'b0};
                remainder <= 0; divide_step <= 0; state <= DIVIDE;
            end
            DIVIDE: begin
                remainder <= quotient_bit ? reduced_remainder[13:0] : shifted_remainder[13:0];
                dividend_quotient <= {dividend_quotient[26:0], quotient_bit};
                divide_step <= divide_step + 1'b1;
                if (divide_step == 27) state <= ROUND;
            end
            ROUND: begin
                token_data <= quotient + {15'b0, increment};
                state <= EMIT;
            end
            EMIT: begin
                if (check_crc) token_crc <= crc_byte(token_crc, crc_input);
                state <= CRC_HIGH;
            end
            CRC_HIGH: begin
                if (check_crc) token_crc <= crc_byte(token_crc, crc_input);
                output_bin <= output_bin + 1'b1;
                if (output_bin != 15) state <= FETCH;
                else if (feature != 63) begin
                    feature <= feature + 1'b1; state <= SAMPLES;
                end else begin done <= 1; state <= IDLE; end
            end
            default: state <= IDLE;
        endcase
    end
endmodule
