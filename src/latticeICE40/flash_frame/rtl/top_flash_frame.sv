module top_flash_frame #(
    parameter integer FRAME_BYTES = 256000,
    parameter integer HANDOFF_CYCLES = 12000,
    parameter integer TIMEOUT_CYCLES = 24000000
)(
    input wire clk,
    inout wire spi_sck, spi_mosi, spi_miso, flash_cs_n
);
    reg [7:0] startup = 0;
    always @(posedge clk) startup <= {startup[6:0], 1'b1};
    wire power_reset = !startup[7];
    wire owner, flash_sck, flash_mosi, flash_select, flash_done;
    wire [7:0] status;
    wire [18:0] count;
    wire [31:0] checksum;
    reg [1:0] selected = 0;
    always @(posedge clk) selected <= {selected[0], flash_cs_n};
    wire host_reset = power_reset || (!owner && !selected[1]);

    wire [7:0] host_rx;
    wire host_rx_valid, host_rx_error, host_tx_ready, host_miso;
    reg [7:0] host_tx;
    reg host_tx_valid, go;

    assign spi_sck = owner ? flash_sck : 1'bz;
    assign spi_mosi = owner ? flash_mosi : 1'bz;
    assign flash_cs_n = owner ? flash_select : 1'bz;
    assign spi_miso = !owner && flash_cs_n && !host_reset ? host_miso : 1'bz;

    spi_byte_link link(
        .clk(clk), .rst(host_reset || owner),
        .spi_sck(spi_sck), .spi_mosi(spi_mosi), .spi_miso(host_miso), .flash_cs_n(flash_cs_n),
        .rx_data(host_rx), .rx_valid(host_rx_valid), .rx_error(host_rx_error),
        .tx_data(host_tx), .tx_valid(host_tx_valid), .tx_ready(host_tx_ready)
    );
    flash_frame #(.FRAME_BYTES(FRAME_BYTES), .HANDOFF_CYCLES(HANDOFF_CYCLES),
                  .TIMEOUT_CYCLES(TIMEOUT_CYCLES)) reader(
        .clk(clk), .rst(power_reset), .go(go), .miso(spi_miso),
        .sck(flash_sck), .mosi(flash_mosi), .owns_bus(owner), .cs_n(flash_select),
        .done(flash_done), .status(status), .count(count), .checksum(checksum)
    );

    localparam [2:0] CMD=0, IDENTITY=1, ACK=2, ARMED=3, RUN=4, RESULT=5, ERROR=6;
    reg [2:0] state;
    reg [3:0] result_index;
    always @* begin
        host_tx_valid = 1;
        case (state)
            IDENTITY: host_tx = 8'hf2;
            ACK: host_tx = 8'ha1;
            ERROR: host_tx = 8'hee;
            RESULT: case (result_index)
                0: host_tx = 8'hf3;
                1: host_tx = status;
                2: host_tx = count[7:0];
                3: host_tx = count[15:8];
                4: host_tx = {5'b0, count[18:16]};
                5: host_tx = 0;
                6: host_tx = checksum[7:0];
                7: host_tx = checksum[15:8];
                8: host_tx = checksum[23:16];
                9: host_tx = checksum[31:24];
                default: host_tx = 0;
            endcase
            default: begin host_tx_valid = 0; host_tx = 0; end
        endcase
    end

    always @(posedge clk) begin
        go <= 0;
        if (power_reset || (host_reset && state != RUN && state != RESULT)) begin
            state <= CMD; result_index <= 0;
        end else if (host_rx_error && state != RUN && state != RESULT) state <= ERROR;
        else case (state)
            CMD: if (host_rx_valid) begin
                case (host_rx)
                    "H": state <= IDENTITY;
                    "B": state <= ACK;
                    default: state <= ERROR;
                endcase
            end
            IDENTITY: if (host_tx_ready) state <= CMD;
            ACK: if (host_tx_ready) state <= ARMED;
            ARMED: if (host_rx_valid) begin
                if (host_rx == "G") begin go <= 1; state <= RUN; end
                else state <= ERROR;
            end
            RUN: if (flash_done) begin state <= RESULT; result_index <= 0; end
            RESULT: if (host_tx_ready) begin
                if (result_index == 9) state <= CMD;
                else result_index <= result_index + 1'b1;
            end
            ERROR: if (host_tx_ready) state <= CMD;
            default: state <= CMD;
        endcase
    end
endmodule
