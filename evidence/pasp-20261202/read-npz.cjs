"use strict";
// Read numeric little-endian NPY members of the archived NPZ score files.
const fs = require("node:fs");
const zlib = require("node:zlib");
const assert = require("node:assert/strict");
const types = {"<f4": Float32Array, "<f8": Float64Array, "<i4": Int32Array,
  "<u4": Uint32Array, "<i2": Int16Array, "<u2": Uint16Array, "|u1": Uint8Array,
  "|i1": Int8Array, "|b1": Uint8Array, "<i8": BigInt64Array, "<u8": BigUint64Array};

function readNpz(path, fields) {
  const zip = fs.readFileSync(path);
  const end = zip.lastIndexOf(Buffer.from([80, 75, 5, 6]));
  assert(end >= 0, "Missing ZIP directory in " + path);
  let offset = zip.readUInt32LE(end + 16);
  const wanted = new Set(fields);
  const output = {};
  while (zip.readUInt32LE(offset) === 0x02014b50) {
    const flags = zip.readUInt16LE(offset + 10);
    const size = zip.readUInt32LE(offset + 20);
    const nameSize = zip.readUInt16LE(offset + 28);
    const extra = zip.readUInt16LE(offset + 30);
    const comment = zip.readUInt16LE(offset + 32);
    const local = zip.readUInt32LE(offset + 42);
    const key = zip.toString("utf8", offset + 46, offset + 46 + nameSize).replace(/\.npy$/, "");
    offset += 46 + nameSize + extra + comment;
    if (!wanted.has(key)) continue;
    const data = local + 30 + zip.readUInt16LE(local + 26) + zip.readUInt16LE(local + 28);
    const compressed = zip.subarray(data, data + size);
    assert(flags === 0 || flags === 8, "Unsupported ZIP method");
    const entry = flags === 8 ? zlib.inflateRawSync(compressed) : compressed;
    assert.equal(entry.toString("ascii", 1, 6), "NUMPY");
    const headerStart = entry[6] === 1 ? 10 : 12;
    const headerLength = entry[6] === 1 ? entry.readUInt16LE(8) : entry.readUInt32LE(8);
    const header = entry.toString("ascii", headerStart, headerStart + headerLength);
    const dtype = header.match(/'descr':\s*'([^']+)'/)[1];
    assert(header.includes("False") && types[dtype], header);
    const payload = entry.subarray(headerStart + headerLength);
    const aligned = payload.buffer.slice(payload.byteOffset, payload.byteOffset + payload.length);
    const typed = new types[dtype](aligned);
    output[key] = dtype.endsWith("i8") || dtype.endsWith("u8") ? Float64Array.from(typed, Number) : typed;
  }
  assert.equal(Object.keys(output).length, wanted.size, "Missing NPZ fields in " + path);
  return output;
}
module.exports = {readNpz};
