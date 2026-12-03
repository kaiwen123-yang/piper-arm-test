"""Read TF Example records from a TFDS episode shard without starting a TF data worker."""
import struct
from pathlib import Path

import google_crc32c
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


def example_type():
    # The wire types and field numbers mirror tensorflow/core/example/{example,feature}.proto.
    definition = descriptor_pb2.FileDescriptorProto(name="r3_example.proto", package="r3", syntax="proto3")
    for name, kind in (("BytesList", 12), ("FloatList", 2), ("Int64List", 3)):
        item = definition.message_type.add(name=name)
        item.field.add(name="value", number=1, type=kind, label=3)
    feature = definition.message_type.add(name="Feature")
    feature.oneof_decl.add(name="kind")
    for number, (name, kind) in enumerate((("bytes_list","BytesList"), ("float_list","FloatList"), ("int64_list","Int64List")), 1):
        feature.field.add(name=name, number=number, label=1, type=11, type_name=".r3."+kind, oneof_index=0)
    features = definition.message_type.add(name="Features")
    entry = features.nested_type.add(name="FeatureEntry")
    entry.options.map_entry = True
    entry.field.add(name="key", number=1, type=9, label=1)
    entry.field.add(name="value", number=2, type=11, type_name=".r3.Feature", label=1)
    features.field.add(name="feature", number=1, type=11, type_name=".r3.Features.FeatureEntry", label=3)
    example = definition.message_type.add(name="Example")
    example.field.add(name="features", number=1, type=11, type_name=".r3.Features", label=1)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(definition)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("r3.Example"))


Example = example_type()


def crc(data):
    value = google_crc32c.value(data)
    return (((value >> 15) | (value << 17)) + 0xA282EAD8) & 0xffffffff


def episodes(shard):
    with Path(shard).open("rb") as source:
        while header := source.read(12):
            length, header_crc = struct.unpack("<QI", header)
            if crc(header[:8]) != header_crc:
                raise ValueError(f"broken length CRC in {shard}")
            payload = source.read(length)
            trailer = source.read(4)
            if len(payload) != length or struct.unpack("<I", trailer)[0] != crc(payload):
                raise ValueError(f"broken data CRC in {shard}")
            record = Example.FromString(payload)
            yield record.features.feature, payload
