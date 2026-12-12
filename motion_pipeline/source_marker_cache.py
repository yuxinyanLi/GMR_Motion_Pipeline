"""Read primitive values from AMASS marker-cache pickle streams without execution.

GLOBAL and REDUCE become inert records. No imported pickle global, constructor,
__setstate__, or other callable from the file is ever invoked.
"""
from dataclasses import dataclass
import io
import pickletools
import zipfile
import numpy as np


@dataclass
class Record:
    constructor: object
    arguments: object
    state: object = None


def literal_pickle(payload):
    stack=[];memo={};mark=object()
    def items():
        i=len(stack)-1
        while stack[i] is not mark:i-=1
        result=stack[i+1:];del stack[i:];return result
    for op,arg,_ in pickletools.genops(payload):
        n=op.name
        if n in ('PROTO','FRAME'):continue
        if n in ('BININT','BININT1','BININT2','LONG1','LONG4','BINFLOAT','BINUNICODE','SHORT_BINUNICODE','BINBYTES','SHORT_BINBYTES'):stack.append(arg)
        elif n=='NONE':stack.append(None)
        elif n=='NEWTRUE':stack.append(True)
        elif n=='NEWFALSE':stack.append(False)
        elif n=='MARK':stack.append(mark)
        elif n in ('BINPUT','LONG_BINPUT'):memo[arg]=stack[-1]
        elif n=='MEMOIZE':memo[len(memo)]=stack[-1]
        elif n in ('BINGET','LONG_BINGET'):stack.append(memo[arg])
        elif n=='GLOBAL':stack.append(('INERT_GLOBAL',arg))
        elif n=='REDUCE':
            args=stack.pop();constructor=stack.pop();stack.append(Record(constructor,args))
        elif n=='BUILD':
            state=stack.pop()
            if not isinstance(stack[-1],Record):raise ValueError('Unexpected BUILD target')
            stack[-1].state=state
        elif n=='EMPTY_TUPLE':stack.append(())
        elif n=='TUPLE':stack.append(tuple(items()))
        elif n in ('TUPLE1','TUPLE2','TUPLE3'):
            count=int(n[-1]);value=tuple(stack[-count:]);del stack[-count:];stack.append(value)
        elif n=='EMPTY_LIST':stack.append([])
        elif n=='APPEND':value=stack.pop();stack[-1].append(value)
        elif n=='APPENDS':values=items();stack[-1].extend(values)
        elif n=='STOP':
            if len(stack)!=1:raise ValueError('Unexpected final stack')
            return stack[0]
        else:raise ValueError('Unsupported opcode '+n)
    raise ValueError('Missing STOP')


def cache_entry(path,member):
    if member not in ('markers_sim.npy','markers_obs.npy','labels_obs.npy'):raise ValueError(member)
    with zipfile.ZipFile(path) as z:
        if z.getinfo(member).file_size>20_000_000:raise ValueError('Oversized cache')
        stream=io.BytesIO(z.read(member))
    version=np.lib.format.read_magic(stream)
    reader={(1,0):np.lib.format.read_array_header_1_0,(2,0):np.lib.format.read_array_header_2_0}[version]
    shape,_,dtype=reader(stream)
    if not dtype.hasobject:raise ValueError('Expected object cache')
    root=literal_pickle(stream.read())
    state=root.state
    if not isinstance(root,Record) or state[0]!=1 or state[1]!=shape or state[3] is not False:raise ValueError('Unexpected outer array')
    values=state[4]
    if len(values)!=shape[0]:raise ValueError('Cache count mismatch')
    if member=='labels_obs.npy':
        if not all(isinstance(v,list) and all(isinstance(n,str) for n in v) for v in values):raise ValueError('Nonliteral labels')
        return values
    result=[]
    for value in values:
        version,shape,dt,fortran,data=value.state
        if version!=1 or len(shape)!=2 or shape[1]!=3 or fortran is not False:raise ValueError('Unexpected point array')
        if dt.arguments[0]!='f8' or dt.state[1]!='<' or len(data)!=int(np.prod(shape))*8:raise ValueError('Unexpected numeric encoding')
        result.append(np.frombuffer(data,dtype='<f8').reshape(shape).copy())
    return result
