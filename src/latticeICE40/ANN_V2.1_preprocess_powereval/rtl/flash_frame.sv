module flash_frame #(
    parameter integer FRAME_BYTES = 256000,
    parameter [23:0] FRAME_ADDRESS = 24'h100000,
    parameter integer HANDOFF_CYCLES = 12000,
    parameter integer TIMEOUT_CYCLES = 24000000,
    parameter integer FLASH_HALF_PERIOD = 4
)(
    input wire clk, rst, go, miso,
    input wire payload_ready, check_crc,
    output wire payload_valid,
    output wire [7:0] payload_byte,
    output wire sck, mosi,
    output reg owns_bus, cs_n, done,
    output reg [7:0] status,
    output reg [18:0] count,
    output wire [31:0] checksum
);
    localparam [2:0] IDLE=0, HANDOFF=1, SELECT=2, SEND=3,
                     RECEIVE=4, GAP=5, RELEASE=6;
    localparam [1:0] WAKE=0, IDENTIFY=1, READ_FRAME=2;
    reg [2:0] state;
    reg [1:0] phase, header_index;
    reg [24:0] timer;
    reg [6:0] gap_cycles;
    reg reading_payload;
    reg [31:0] crc;
    reg [7:0] tx;
    wire [7:0] rx;
    wire byte_done;

    assign checksum = ~crc;
    assign payload_valid = state == RECEIVE && byte_done && phase == READ_FRAME && reading_payload;
    assign payload_byte = rx;
    wire start_byte = state == SEND && (!reading_payload || payload_ready);
    flash_byte #(.HALF_PERIOD(FLASH_HALF_PERIOD)) shifter (
        .clk(clk), .rst(rst || !owns_bus), .start(start_byte),
        .tx(tx), .miso(miso), .sck(sck), .mosi(mosi),
        .busy(), .done(byte_done), .rx(rx)
    );

    // Reflected CRC-32 as used by Python's zlib.crc32.
    function automatic [31:0] crc_byte(input [31:0] previous, input [7:0] data);
        reg [31:0] next_crc;
        integer bit_index;
        begin
            next_crc = previous ^ {24'b0, data};
            for (bit_index=0; bit_index<8; bit_index=bit_index+1)
                next_crc = (next_crc >> 1) ^ (next_crc[0] ? 32'hedb88320 : 32'b0);
            crc_byte = next_crc;
        end
    endfunction

    always @* begin
        tx = 0;
        case (phase)
            WAKE: tx = 8'hab;
            IDENTIFY: if (header_index == 0) tx = 8'h9f;
            READ_FRAME: if (!reading_payload) begin
                case (header_index)
                    0: tx = 8'h03;
                    1: tx = FRAME_ADDRESS[23:16];
                    2: tx = FRAME_ADDRESS[15:8];
                    3: tx = FRAME_ADDRESS[7:0];
                endcase
            end
            default: begin end
        endcase
    end

    wire [7:0] expected_id = header_index == 1 ? 8'hef :
                              header_index == 2 ? 8'h40 : 8'h16;
    task automatic next_command(input [1:0] next_phase);
        begin
            cs_n <= 1; gap_cycles <= 0; phase <= next_phase;
            header_index <= 0; state <= GAP;
        end
    endtask

    task automatic finish(input [7:0] result);
        begin
            status <= result; cs_n <= 1; state <= RELEASE;
        end
    endtask

    always @(posedge clk) begin
        done <= 0;
        if (rst) begin
            state <= IDLE; phase <= WAKE; header_index <= 0;
            timer <= 0; gap_cycles <= 0; reading_payload <= 0;
            owns_bus <= 0; cs_n <= 1; status <= 0; count <= 0; crc <= 32'hffffffff;
        end else begin
            if (state != IDLE && state != RELEASE) timer <= timer + 1'b1;
            if (state != IDLE && state != RELEASE && timer == TIMEOUT_CYCLES-1)
                finish(8'h02);
            else case (state)
                IDLE: if (go) begin
                    timer <= 0; count <= 0; crc <= 32'hffffffff;
                    phase <= WAKE; header_index <= 0; reading_payload <= 0;
                    status <= 0; state <= HANDOFF;
                end
                HANDOFF: if (timer == HANDOFF_CYCLES-1) begin
                    owns_bus <= 1; state <= SELECT;
                end
                SELECT: begin cs_n <= 0; state <= SEND; end
                SEND: if (start_byte) state <= RECEIVE;
                RECEIVE: if (byte_done) begin
                    state <= SEND;
                    case (phase)
                        WAKE: next_command(IDENTIFY);
                        IDENTIFY: begin
                            if (header_index != 0 && rx != expected_id) finish(8'h01);
                            else if (header_index == 3) next_command(READ_FRAME);
                            else header_index <= header_index + 1'b1;
                        end
                        READ_FRAME: if (!reading_payload) begin
                            if (header_index == 3) reading_payload <= 1;
                            else header_index <= header_index + 1'b1;
                        end else begin
                            count <= count + 1'b1;
                            if (check_crc) crc <= crc_byte(crc, rx);
                            if (count == FRAME_BYTES-1) finish(8'h00);
                        end
                        default: finish(8'h02);
                    endcase
                end
                GAP: if (gap_cycles == 119) state <= SELECT;
                     else gap_cycles <= gap_cycles + 1'b1;
                RELEASE: begin owns_bus <= 0; done <= 1; state <= IDLE; end
                default: finish(8'h02);
            endcase
        end
    end
endmodule
