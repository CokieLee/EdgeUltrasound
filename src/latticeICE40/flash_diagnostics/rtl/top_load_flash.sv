module top_load_flash #(
    parameter integer HANDOFF_CYCLES=12000,
    parameter integer TIMEOUT_CYCLES=1200000
)(
    input wire clk,
    inout wire spi_sck, spi_mosi, spi_miso, flash_cs_n
);
    reg [7:0] startup=0;
    always @(posedge clk) startup<={startup[6:0],1'b1};
    wire power_reset = !startup[7];
    wire owner, flash_sck, flash_mosi, flash_select, flash_done;
    wire [7:0] flash_status;
    wire [23:0] jedec_id;
    reg [1:0] selected=0;
    always @(posedge clk) selected<={selected[0],flash_cs_n};
    wire host_reset = power_reset || (!owner && !selected[1]);

    wire [7:0] host_rx;
    wire host_rx_valid, host_rx_error, host_tx_ready, host_miso;
    reg [7:0] host_tx;
    reg host_tx_valid;

    assign spi_sck = owner ? flash_sck : 1'bz;
    assign spi_mosi = owner ? flash_mosi : 1'bz;
    assign flash_cs_n = owner ? flash_select : 1'bz;
    assign spi_miso = !owner && flash_cs_n && !host_reset ? host_miso : 1'bz;
    spi_byte_link link(.clk(clk),.rst(host_reset || owner),
        .spi_sck(spi_sck),.spi_mosi(spi_mosi),.spi_miso(host_miso),.flash_cs_n(flash_cs_n),
        .rx_data(host_rx),.rx_valid(host_rx_valid),.rx_error(host_rx_error),
        .tx_data(host_tx),.tx_valid(host_tx_valid),.tx_ready(host_tx_ready));

    reg [7:0] data [0:31];
    reg [3:0] page;
    reg writing, go;
    reg [4:0] index;
    reg [7:0] result;
    wire [4:0] payload_index, read_index;
    wire [7:0] read_byte;
    wire read_valid;
    flash_operation #(.HANDOFF_CYCLES(HANDOFF_CYCLES),.TIMEOUT_CYCLES(TIMEOUT_CYCLES)) operation(
        .clk(clk),.rst(power_reset),.go(go),.write_page(writing),.page(page),
        .payload_byte(data[payload_index]),.payload_index(payload_index),
        .read_byte(read_byte),.read_valid(read_valid),.read_index(read_index),
        .flash_miso(spi_miso),.flash_sck(flash_sck),.flash_mosi(flash_mosi),
        .owns_bus(owner),.cs_n(flash_select),.done(flash_done),.status(flash_status),.jedec_id(jedec_id));

    localparam [3:0] CMD=0, IDENTITY=1, PAGE=2, DATA=3, ACK=4,
        ARMED=5, RUN=6, RESULT=7, STATUS=8, READBACK=9, ERROR=10, ID_BYTE0=11, ID_BYTE1=12, ID_BYTE2=13;
    reg [3:0] state;
    // Only the data buffer ever writes these bytes. No initialization is needed.
    always @(posedge clk) begin
        if (read_valid) data[read_index]<=read_byte;
        else if (state==DATA && host_rx_valid) data[index]<=host_rx;
    end

    always @* begin
        host_tx_valid=1;
        case (state)
            IDENTITY: host_tx=8'hf0;
            ACK: host_tx=8'ha1;
            RESULT: host_tx=8'hf1;
            STATUS: host_tx=result;
            ID_BYTE0: host_tx=jedec_id[23:16];
            ID_BYTE1: host_tx=jedec_id[15:8];
            ID_BYTE2: host_tx=jedec_id[7:0];
            READBACK: host_tx=data[index];
            ERROR: host_tx=8'hee;
            default: begin host_tx_valid=0; host_tx=0; end
        endcase
    end

    always @(posedge clk) begin
        go<=0;
        if (power_reset || (host_reset && state!=RUN && state!=RESULT)) begin
            state<=CMD; page<=0; writing<=0; index<=0; result<=0;
        end else if (host_rx_error && state!=RUN) state<=ERROR;
        else case (state)
            CMD: if (host_rx_valid) begin
                index<=0;
                case (host_rx)
                    "H": state<=IDENTITY;
                    "W","R": begin writing<=host_rx=="W"; state<=PAGE; end
                    default: state<=ERROR;
                endcase
            end
            IDENTITY: if (host_tx_ready) state<=CMD;
            PAGE: if (host_rx_valid) begin
                if (host_rx>15) state<=ERROR;
                else begin page<=host_rx[3:0]; state<=writing ? DATA : ACK; end
            end
            DATA: if (host_rx_valid) begin
                if (index==31) state<=ACK;
                else index<=index+1'b1;
            end
            ACK: if (host_tx_ready) state<=ARMED;
            ARMED: if (host_rx_valid) begin
                if (host_rx=="G") begin go<=1; state<=RUN; end
                else state<=ERROR;
            end
            RUN: if (flash_done) begin result<=flash_status; state<=RESULT; end
            RESULT: if (host_tx_ready) state<=STATUS;
            STATUS: if (host_tx_ready) state<=ID_BYTE0;
            ID_BYTE0: if (host_tx_ready) state<=ID_BYTE1;
            ID_BYTE1: if (host_tx_ready) state<=ID_BYTE2;
            ID_BYTE2: if (host_tx_ready) begin
                index<=0; state<=result==0 ? READBACK : CMD;
            end
            READBACK: if (host_tx_ready) begin
                if (index==31) state<=CMD;
                else index<=index+1'b1;
            end
            ERROR: if (host_tx_ready) state<=CMD;
            default: state<=CMD;
        endcase
    end
endmodule
