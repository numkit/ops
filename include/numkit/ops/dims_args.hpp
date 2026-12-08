#pragma once
// ops/include/numkit/ops/dims_args.hpp
//
// Dimension-argument and trailing class-name / `'like'` parsers for array-creation
// builtins (`zeros` / `ones` / `rand` / `randn` / ...).

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/ops/value_factory.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>

namespace numkit {

using ops::DimsArg;

inline DimsArg parseDimsArgs(keel::ArrayRef<Value> args, keel::StringRef fn)
{
    if (args.empty())
        return {1, 1, 0};

    if (args.size() == 1 && !args[0].isScalar() && args[0].numel() >= 2) {
        argcheck::arrayDimReal(args[0], fn);
        keel::ArenaTemp scratch = keel::get_scratch();
        const keel::ArrayRef<keel::f64> dv = args[0].viewDouble(scratch);
        const keel::usize r = argcheck::arrayDim(dv[0], fn);
        const keel::usize c = argcheck::arrayDim(dv[1], fn);
        const keel::usize p = (dv.size() >= 3) ? argcheck::arrayDim(dv[2], fn) : 0;
        return {r, c, p};
    }

    if (args.size() == 1) {
        const keel::usize n = argcheck::arrayDim(args[0], fn);
        return {n, n, 0};
    }

    const keel::usize r = argcheck::arrayDim(args[0], fn);
    const keel::usize c = argcheck::arrayDim(args[1], fn);
    if (args.size() >= 3) {
        const keel::usize p = argcheck::arrayDim(args[2], fn);
        return {r, c, p};
    }
    return {r, c, 0};
}

inline keel::Array<keel::usize> parseDimsArgsND(keel::ArrayRef<Value> args,
                                                keel::StringRef fn,
                                                keel::Allocator *mr = nullptr)
{
    keel::Array<keel::usize> out(mr);
    if (args.empty()) {
        out.push_back(1);
        out.push_back(1);
        return out;
    }
    if (args.size() == 1 && !args[0].isScalar() && args[0].numel() >= 2) {
        argcheck::arrayDimReal(args[0], fn);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> dv = args[0].viewDouble(scratch);
        const keel::usize n = dv.size();
        out.reserve(n);
        for (keel::usize i = 0; i < n; ++i)
            out.push_back(argcheck::arrayDim(dv[i], fn));
        return out;
    }
    if (args.size() == 1) {
        const keel::usize n = argcheck::arrayDim(args[0], fn);
        out.push_back(n);
        out.push_back(n);
        return out;
    }
    out.reserve(args.size());
    for (const auto &a : args)
        out.push_back(argcheck::arrayDim(a, fn));
    return out;
}

inline void stripTrailingOnes(keel::Array<keel::usize> &dims)
{
    while (dims.size() > 2 && dims.back() == 1)
        dims.pop_back();
}

inline bool valueTypeFromName(keel::StringRef name, ValueType &out)
{
    if      (name == "double")  { out = ValueType::DOUBLE;  return true; }
    else if (name == "single")  { out = ValueType::SINGLE;  return true; }
    else if (name == "int8")    { out = ValueType::INT8;    return true; }
    else if (name == "int16")   { out = ValueType::INT16;   return true; }
    else if (name == "int32")   { out = ValueType::INT32;   return true; }
    else if (name == "int64")   { out = ValueType::INT64;   return true; }
    else if (name == "uint8")   { out = ValueType::UINT8;   return true; }
    else if (name == "uint16")  { out = ValueType::UINT16;  return true; }
    else if (name == "uint32")  { out = ValueType::UINT32;  return true; }
    else if (name == "uint64")  { out = ValueType::UINT64;  return true; }
    else if (name == "logical") { out = ValueType::LOGICAL; return true; }
    return false;
}

inline keel::ArrayRef<Value> extractTypeArg(keel::ArrayRef<Value> args, ValueType &outType)
{
    outType = ValueType::DOUBLE;
    if (args.empty()) return args;

    if (args.size() >= 2) {
        const Value &maybeLike = args[args.size() - 2];
        if (maybeLike.isText() && maybeLike.toString() == "like") {
            outType = args[args.size() - 1].type();
            return keel::ArrayRef<Value>(args.data(), args.size() - 2);
        }
    }

    const Value &last = args[args.size() - 1];
    if (last.isText()) {
        ValueType t;
        if (valueTypeFromName(last.toString(), t)) {
            outType = t;
            return keel::ArrayRef<Value>(args.data(), args.size() - 1);
        }
    }
    return args;
}

inline Value createMatrixND(const keel::usize *dims, keel::usize nDims,
                            ValueType type, keel::Allocator *mr = nullptr)
{
    const keel::i32 nd = keel::as<keel::i32>(nDims);
    if (nd <= 1) return Value::matrix(nd == 1 ? dims[0] : 0, 1, type, mr);
    if (nd == 2) return Value::matrix(dims[0], dims[1], type, mr);
    if (nd == 3) return Value::matrix3d(dims[0], dims[1], dims[2], type, mr);
    return Value::matrixND(dims, nd, type, mr);
}

} // namespace numkit
