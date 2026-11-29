`timescale 1ns/1ps
module tb_flash;
    reg clk=0;
    always #41.667 clk=~clk;
    reg rst=1, go=0, write_page=0;
    wire sck, mosi, cs_n, owns_bus, done, stored;
    wire [4:0] address, read_index;
    wire [7:0] read_byte, status;
    wire [23:0] jedec_id;
    wire [7:0] payload = {address,3'b101};
    wire miso;

    flash_operation #(.HANDOFF_CYCLES(32),.TIMEOUT_CYCLES(40000)) dut(
        .clk(clk),.rst(rst),.go(go),.write_page(write_page),.page(4'd3),
        .payload_byte(payload),.payload_index(address),.read_byte(read_byte),
        .read_valid(stored),.read_index(read_index),.flash_miso(miso),
        .flash_sck(sck),.flash_mosi(mosi),.owns_bus(owns_bus),
        .cs_n(cs_n),.done(done),.status(status),.jedec_id(jedec_id));

    reg [7:0] memory [0:31];
    reg [7:0] command=0, shift=0, response;
    reg [23:0] flash_address=0;
    reg wel=0, wip=0, sleeping=1;
    time last_wake=0;
    wire [7:0] incoming={shift[6:0],mosi};
    integer bit_no=0, octet=0, i, read_count=0, programs=0;
    always @* begin
        response=8'hff;
        case (command)
            8'h9f: if (!sleeping) case (octet)
                1: response=8'hef;
                2: response=8'h40;
                3: response=8'h16;
                default: response=8'hff;
            endcase
            8'h05: response={6'b0,wel,wip};
            8'h03: if (octet>=4 && octet<36) response=memory[octet-4];
            default: begin end
        endcase
    end
    assign miso = cs_n ? 1'bz : response[7-bit_no];

    // Minimal Winbond mode-0 model for the commands we exercise.
    always @(posedge sck or posedge cs_n) begin
        if (cs_n) begin
            if (command==8'hab) begin
                sleeping<=0;
                last_wake<=$time;
            end
            if (command==8'h9f && $time-last_wake<10000) $fatal(1,"Flash wake gap too short");
            if (command==8'h06) wel<=1;
            if (command==8'h02 && octet==36) begin
                wel<=0; wip<=1; programs<=programs+1;
            end
            if (command==8'h05 && wip) wip<=0;
            octet<=0; bit_no<=0; command<=0; shift<=0; flash_address<=0;
        end else begin
            shift<=incoming;
            if (bit_no==7) begin
                if (octet==0) command<=incoming;
                if (command==8'h02 || command==8'h03) begin
                    if (octet>=1 && octet<=3) flash_address<={flash_address[15:0],incoming};
                    if (octet>=4 && octet<36) begin
                        if (flash_address!==24'h3ff300) $fatal(1,"Wrong scratch address %h",flash_address);
                        if (command==8'h02) begin
                            if (!wel) $fatal(1,"Programming without write enable");
                            memory[octet-4]<=memory[octet-4]&incoming;
                        end
                    end
                end
                bit_no<=0;
                octet<=octet+1;
            end else bit_no<=bit_no+1;
        end
    end

    always @(negedge clk) if (stored) begin
        if (read_byte !== {read_index,3'b101}) $fatal(1,"Readback mismatch at %d",read_index);
        read_count=read_count+1;
    end

    task run(input writing, input [7:0] expected_status, input integer expected_reads);
        begin
            @(negedge clk);
            read_count=0; go=1; write_page=writing;
            @(negedge clk); go=0;
            wait(done);
            repeat(2) @(posedge clk);
            if (owns_bus || !cs_n || status!==expected_status || jedec_id!==24'hef4016 || read_count!=expected_reads)
                $fatal(1,"Wrong result: status=%h reads=%d owns=%b",status,read_count,owns_bus);
        end
    endtask

    initial begin
        for (i=0;i<32;i=i+1) memory[i]=8'hff;
        repeat(4) @(negedge clk);
        rst=0;
        run(1,8'h00,32);
        run(0,8'h00,32);
        run(1,8'h02,0);
        if (programs!=1) $fatal(1,"A nonblank location was programmed");
        $display("PASS JEDEC, scratch program, read-only, and nonblank refusal");
        $finish;
    end
    initial begin
        #6000000;
        $fatal(1,"Flash simulation timeout");
    end
endmodule
