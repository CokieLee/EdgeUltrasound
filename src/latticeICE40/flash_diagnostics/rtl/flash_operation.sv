module flash_operation #(
    parameter integer HANDOFF_CYCLES=12000,
    parameter integer TIMEOUT_CYCLES=1200000
)(
    input wire clk, rst, go, write_page,
    input wire [3:0] page,
    input wire [7:0] payload_byte,
    output wire [4:0] payload_index,
    output reg [7:0] read_byte,
    output reg read_valid,
    output reg [4:0] read_index,
    input wire flash_miso,
    output wire flash_sck, flash_mosi,
    output reg owns_bus, cs_n, done,
    output reg [7:0] status,
    output reg [23:0] jedec_id
);
    localparam [3:0] IDLE=0, HANDOFF=1, SELECT=2, SEND=3, WAIT_BYTE=4, GAP=5;
    localparam [2:0] JEDEC=0, CHECK_BLANK=1, WREN=2, WEL=3, PROGRAM=4, WIP=5, READBACK=6, WAKE=7;
    reg [3:0] state;
    reg [2:0] operation;
    reg [5:0] idx;
    reg [23:0] timer;
    reg [6:0] gap_count;
    reg [7:0] tx;
    wire [7:0] rx;
    wire byte_done;
    wire byte_start = state==SEND;
    // Data begins after command and a three-byte address.
    wire [5:0] data_index = idx-6'd4;
    assign payload_index = data_index[4:0];

    flash_byte engine(.clk(clk), .rst(rst || !owns_bus), .start(byte_start),
        .tx(tx), .miso(flash_miso), .sck(flash_sck), .mosi(flash_mosi),
        .busy(), .done(byte_done), .rx(rx));

    always @* begin
        tx=0;
        case (operation)
            JEDEC: if (idx==0) tx=8'h9f;
            WAKE: tx=8'hab;
            WREN: tx=8'h06;
            WEL, WIP: if (idx==0) tx=8'h05;
            default: case (idx)
                0: tx=(operation==PROGRAM ? 8'h02 : 8'h03);
                1: tx=8'h3f;
                2: tx={4'hf,page};
                3: tx=8'h00;
                default: if (operation==PROGRAM) tx=payload_byte;
            endcase
        endcase
    end

    task automatic next_command(input [2:0] next_op);
        begin
            cs_n<=1; operation<=next_op; idx<=0; gap_count<=0; state<=GAP;
        end
    endtask

    task automatic finish(input [7:0] code);
        begin
            cs_n<=1; owns_bus<=0; status<=code; done<=1; state<=IDLE;
        end
    endtask

    always @(posedge clk) begin
        done<=0; read_valid<=0;
        if (rst) begin
            state<=IDLE; operation<=JEDEC; idx<=0; timer<=0; gap_count<=0;
            owns_bus<=0; cs_n<=1; status<=0; read_byte<=0;
            read_index<=0; jedec_id<=0;
        end else begin
            if (state!=IDLE) timer<=timer+1'b1;
            if (state!=IDLE && timer==TIMEOUT_CYCLES-1) finish(8'h04);
            else case (state)
                IDLE: if (go) begin timer<=0; jedec_id<=0; state<=HANDOFF; end
                HANDOFF: if (timer==HANDOFF_CYCLES-1) begin
                    owns_bus<=1; operation<=WAKE; idx<=0; state<=SELECT;
                end
                SELECT: begin cs_n<=0; state<=SEND; end
                SEND: state<=WAIT_BYTE;
                GAP: if (gap_count==119) state<=SELECT;
                     else gap_count<=gap_count+1'b1;
                WAIT_BYTE: if (byte_done) begin
                    idx<=idx+1'b1;
                    state<=SEND;
                    case (operation)
                        JEDEC: case (idx)
                            1: jedec_id[23:16]<=rx;
                            2: jedec_id[15:8]<=rx;
                            3: begin
                                jedec_id[7:0]<=rx;
                                if ({jedec_id[23:8],rx}!=24'hef4016) finish(8'h01);
                                else next_command(write_page ? CHECK_BLANK : READBACK);
                            end
                            default: begin end
                        endcase
                        CHECK_BLANK: if (idx>=4) begin
                            if (rx!=8'hff) finish(8'h02);
                            else if (idx==35) next_command(WREN);
                        end
                        WAKE: next_command(JEDEC);
                        WREN: next_command(WEL);
                        WEL: if (idx==1) begin
                            if (rx[1:0]!=2'b10) finish(8'h03);
                            else next_command(PROGRAM);
                        end
                        PROGRAM: if (idx==35) next_command(WIP);
                        WIP: if (idx==1) next_command(rx[0] ? WIP : READBACK);
                        READBACK: if (idx>=4) begin
                            read_byte<=rx; read_index<=data_index[4:0]; read_valid<=1;
                            if (idx==35) finish(8'h00);
                        end
                        default: finish(8'h04);
                    endcase
                end
                default: finish(8'h04);
            endcase
        end
    end
endmodule
