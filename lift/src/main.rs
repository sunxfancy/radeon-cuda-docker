// SPDX-License-Identifier: MPL-2.0
#![allow(dead_code,unused_imports,unused_variables,unused_mut)]
mod instruction;
mod cubin_parser;
mod disassembler;
mod dwarf_parser;
mod ptx_recovery;

mod native;
mod worker;
mod texture;

fn main() {
    if std::env::args_os().len() > 1 {
        if let Err(message) = if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--worker")) { worker::cli() } else { native::cli() } {
            eprintln!("{message}");
            std::process::exit(1);
        }
        return;
    }
    let input = std::io::read_to_string(std::io::stdin()).unwrap();
    let mut rec = ptx_recovery::PtxReconstructor::new(80);
    for i in disassembler::TextDisassemblyParser::parse_cuobjdump_output(&input) {
        println!("{}", serde_json::json!([i.address,i.opcode,i.instruction_text,rec.reconstruct_instruction(&i)]));
    }
}
