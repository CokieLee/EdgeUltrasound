module top_snn_preprocess #(
    parameter [31:0] SETTLE_CYCLES = 32'd24000000,
    parameter [31:0] BENCH_CYCLES = 32'd360000000,
    parameter integer HANDOFF_CYCLES = 12000,
    parameter integer FLASH_HALF_PERIOD = 1
)(
    input wire clk,
    inout wire spi_sck, spi_mosi, spi_miso, flash_cs_n
);
    `include "weights/model_id.svh"

    reg [7:0] startup = 0;
    always @(posedge clk) startup <= {startup[6:0], 1'b1};
    wire power_reset = !startup[7];
    wire owner, flash_sck, flash_mosi, flash_select, flash_done;
    wire [7:0] flash_status, rf_byte;
    wire rf_valid, rf_ready;
    wire [31:0] rf_crc;
    reg [1:0] selected = 0;
    always @(posedge clk) selected <= {selected[0], flash_cs_n};
    wire host_reset = power_reset || (!owner && !selected[1]);

    assign spi_sck = owner ? flash_sck : 1'bz;
    assign spi_mosi = owner ? flash_mosi : 1'bz;
    assign flash_cs_n = owner ? flash_select : 1'bz;

    wire [7:0] host_rx;
    wire host_rx_valid, host_rx_error, host_tx_ready, host_miso;
    reg [7:0] host_tx;
    reg host_tx_valid;
    assign spi_miso = !owner && flash_cs_n && !host_reset ? host_miso : 1'bz;
    spi_byte_link link(
        .clk(clk), .rst(host_reset || owner),
        .spi_sck(spi_sck), .spi_mosi(spi_mosi), .flash_cs_n(flash_cs_n), .spi_miso(host_miso),
        .rx_data(host_rx), .rx_valid(host_rx_valid), .rx_error(host_rx_error),
        .tx_data(host_tx), .tx_valid(host_tx_valid), .tx_ready(host_tx_ready)
    );

    wire tokens_done, token_we, token_done, frame_done;
    wire [9:0] token_waddr;
    wire [15:0] token_data, token_crc;
    wire signed [31:0] score;
    reg benchmark;
    localparam [3:0] CMD=0, IDENTITY=1, ACK=2, ARMED=3, ERROR=4,
        SETTLE=5, BEGIN_PASS=6, WAIT_RF=7, RESET_SNN=8, LAUNCH=9, WAIT_SNN=10, RESULT=11;
    reg [3:0] state;
    wire begin_pass = state == BEGIN_PASS;
    wire measuring = state >= BEGIN_PASS && state <= WAIT_SNN;
    wire preserve_state = state >= SETTLE;
    wire check_crc = !benchmark;

    flash_frame #(.HANDOFF_CYCLES(HANDOFF_CYCLES), .FLASH_HALF_PERIOD(FLASH_HALF_PERIOD)) reader(
        .clk(clk), .rst(power_reset), .go(begin_pass), .miso(spi_miso),
        .payload_ready(rf_ready), .check_crc(check_crc),
        .payload_valid(rf_valid), .payload_byte(rf_byte),
        .sck(flash_sck), .mosi(flash_mosi), .owns_bus(owner), .cs_n(flash_select),
        .done(flash_done), .status(flash_status), .count(), .checksum(rf_crc)
    );
    rf_preprocess preprocess(
        .clk(clk), .rst(power_reset), .start(begin_pass), .check_crc(check_crc),
        .byte_valid(rf_valid), .byte_data(rf_byte), .byte_ready(rf_ready),
        .token_we(token_we), .token_waddr(token_waddr), .token_data(token_data),
        .done(tokens_done), .token_crc(token_crc)
    );
    snn_v2_core core(
        .clk(clk), .rst(power_reset), .new_frame(state == RESET_SNN),
        .start_token(state == LAUNCH),
        .token_we(token_we), .token_waddr(token_waddr), .token_data(token_data),
        .trace_neuron(3'd0), .spikes1(), .spikes2(), .trace_v1(), .trace_v2(),
        .busy(), .token_done(token_done), .frame_done(frame_done), .score(score)
    );

    reg [4:0] tx_index;
    reg [31:0] elapsed, completed;
    reg signed [31:0] first_score;
    reg score_changed;
    reg [7:0] status;
    localparam [79:0] ID_REPLY = {8'hb8, 8'h01, MODEL_ID};

    always @* begin
        host_tx = 0;
        host_tx_valid = 1;
        case (state)
            IDENTITY: host_tx = ID_REPLY[(5'd9-tx_index)*8 +: 8];
            ACK: host_tx = 8'ha1;
            ERROR: host_tx = 8'hee;
            RESULT: case (tx_index)
                0: host_tx = 8'hd3;
                1: host_tx = status;
                2: host_tx = elapsed[7:0];
                3: host_tx = elapsed[15:8];
                4: host_tx = elapsed[23:16];
                5: host_tx = elapsed[31:24];
                6: host_tx = completed[7:0];
                7: host_tx = completed[15:8];
                8: host_tx = completed[23:16];
                9: host_tx = completed[31:24];
                10: host_tx = score[7:0];
                11: host_tx = score[15:8];
                12: host_tx = score[23:16];
                13: host_tx = score[31:24];
                14: host_tx = {7'b0, score_changed};
                15: host_tx = rf_crc[7:0];
                16: host_tx = rf_crc[15:8];
                17: host_tx = rf_crc[23:16];
                18: host_tx = rf_crc[31:24];
                19: host_tx = token_crc[7:0];
                20: host_tx = token_crc[15:8];
                default: host_tx = 0;
            endcase
            default: host_tx_valid = 0;
        endcase
    end

    always @(posedge clk) begin
        if (power_reset || (host_reset && !preserve_state)) begin
            state <= CMD; tx_index <= 0; benchmark <= 0; status <= 0;
            elapsed <= 0; completed <= 0;
            first_score <= 0; score_changed <= 0;
        end else begin
            if (measuring) elapsed <= elapsed + 1'b1;
            if (host_rx_error && !preserve_state) state <= ERROR;
            else case (state)
                CMD: if (host_rx_valid) begin
                    tx_index <= 0;
                    case (host_rx)
                        "H": state <= IDENTITY;
                        "I", "B": begin benchmark <= host_rx == "B"; state <= ACK; end
                        default: state <= ERROR;
                    endcase
                end
                IDENTITY: if (host_tx_ready) begin
                    if (tx_index == 9) state <= CMD;
                    else tx_index <= tx_index + 1'b1;
                end
                ACK: if (host_tx_ready) state <= ARMED;
                ARMED: if (host_rx_valid) begin
                    if (host_rx == "G") begin
                        status <= 0; tx_index <= 0; elapsed <= 0; completed <= 0;
                        score_changed <= 0;
                        state <= benchmark ? SETTLE : BEGIN_PASS;
                    end else state <= ERROR;
                end
                SETTLE: begin
                    if (elapsed == SETTLE_CYCLES-1) begin
                        elapsed <= 0; state <= BEGIN_PASS;
                    end else elapsed <= elapsed + 1'b1;
                end
                BEGIN_PASS: state <= WAIT_RF;
                WAIT_RF: begin
                    if (flash_done && flash_status != 0) begin
                        status <= flash_status; state <= RESULT;
                    end else if (tokens_done) state <= RESET_SNN;
                end
                RESET_SNN: state <= LAUNCH;
                LAUNCH: state <= WAIT_SNN;
                WAIT_SNN: if (frame_done) begin
                    completed <= completed + 1'b1;
                    if (completed == 0) first_score <= score;
                    else if (score != first_score) score_changed <= 1;
                    state <= !benchmark || elapsed >= BENCH_CYCLES-1 ? RESULT : BEGIN_PASS;
                end else if (token_done) state <= LAUNCH;
                RESULT: if (host_tx_ready) begin
                    if (tx_index == 20) state <= CMD;
                    else tx_index <= tx_index + 1'b1;
                end
                ERROR: if (host_tx_ready) state <= CMD;
                default: state <= CMD;
            endcase
        end
    end
endmodule
