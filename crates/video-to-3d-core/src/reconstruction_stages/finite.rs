//! Finds the first NaN or infinite float of a serializable value without building its
//! document: a serializer that only inspects floats and tracks the field path.

use serde::ser::{self, Serialize};
use std::fmt;

#[cfg(test)]
pub(super) fn first_non_finite<T: Serialize>(value: &T) -> Option<String> {
    first_non_finite_with_cancel(value, &mut || Ok(())).expect("no-op validation cannot cancel")
}

pub(super) fn first_non_finite_with_cancel<T: Serialize>(
    value: &T,
    poll: &mut dyn FnMut() -> Result<(), String>,
) -> Result<Option<String>, String> {
    let mut probe = Probe {
        path: Vec::new(),
        poll,
    };
    match value.serialize(&mut probe) {
        Ok(()) => Ok(None),
        Err(Found::NonFinite(field)) => Ok(Some(field)),
        Err(Found::Canceled(message)) => Err(message),
    }
}

struct Probe<'a> {
    path: Vec<String>,
    poll: &'a mut dyn FnMut() -> Result<(), String>,
}

impl Probe<'_> {
    fn poll(&mut self) -> Result<(), Found> {
        (self.poll)().map_err(Found::Canceled)
    }

    fn check(&mut self, finite: bool) -> Result<(), Found> {
        self.poll()?;
        if finite {
            Ok(())
        } else {
            Err(Found::NonFinite(self.path.join(".")))
        }
    }

    fn nested<T: ?Sized + Serialize>(&mut self, key: String, value: &T) -> Result<(), Found> {
        self.poll()?;
        self.path.push(key);
        value.serialize(&mut *self)?;
        self.path.pop();
        Ok(())
    }
}

#[derive(Debug)]
enum Found {
    NonFinite(String),
    Canceled(String),
}

impl fmt::Display for Found {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(field) => write!(formatter, "non-finite value at `{field}`"),
            Self::Canceled(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for Found {}

impl ser::Error for Found {
    fn custom<T: fmt::Display>(message: T) -> Self {
        Self::NonFinite(message.to_string())
    }
}

macro_rules! ignore {
    ($($method:ident: $type:ty),* $(,)?) => {
        $(fn $method(self, _: $type) -> Result<(), Found> { self.poll() })*
    };
}

impl ser::Serializer for &mut Probe<'_> {
    type Ok = ();
    type Error = Found;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    ignore!(
        serialize_bool: bool, serialize_i8: i8, serialize_i16: i16, serialize_i32: i32,
        serialize_i64: i64, serialize_u8: u8, serialize_u16: u16, serialize_u32: u32,
        serialize_u64: u64, serialize_char: char, serialize_str: &str,
        serialize_bytes: &[u8], serialize_unit_struct: &'static str,
    );

    fn serialize_f32(self, value: f32) -> Result<(), Found> {
        self.check(value.is_finite())
    }

    fn serialize_f64(self, value: f64) -> Result<(), Found> {
        self.check(value.is_finite())
    }

    fn serialize_none(self) -> Result<(), Found> {
        Ok(())
    }

    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<(), Found> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<(), Found> {
        Ok(())
    }

    fn serialize_unit_variant(self, _: &'static str, _: u32, _: &'static str) -> Result<(), Found> {
        Ok(())
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        value: &T,
    ) -> Result<(), Found> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<(), Found> {
        self.nested(variant.to_owned(), value)
    }

    fn serialize_seq(self, _: Option<usize>) -> Result<Self, Found> {
        self.path.push(String::new());
        Ok(self)
    }

    fn serialize_tuple(self, len: usize) -> Result<Self, Found> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_struct(self, _: &'static str, len: usize) -> Result<Self, Found> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        len: usize,
    ) -> Result<Self, Found> {
        self.serialize_seq(Some(len))
    }

    fn serialize_map(self, _: Option<usize>) -> Result<Self, Found> {
        Ok(self)
    }

    fn serialize_struct(self, _: &'static str, _: usize) -> Result<Self, Found> {
        Ok(self)
    }

    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self, Found> {
        Ok(self)
    }
}

/// Sequences keep a running element index as the last path segment.
macro_rules! sequence {
    ($($trait:ident :: $method:ident),* $(,)?) => {
        $(impl ser::$trait for &mut Probe<'_> {
            type Ok = ();
            type Error = Found;

            fn $method<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Found> {
                self.poll()?;
                let index = self.path.last_mut().expect("sequence path segment");
                let current: usize = index.parse().map_or(0, |last: usize| last + 1);
                *index = current.to_string();
                value.serialize(&mut **self)
            }

            fn end(self) -> Result<(), Found> {
                self.path.pop();
                Ok(())
            }
        })*
    };
}

sequence!(
    SerializeSeq::serialize_element,
    SerializeTuple::serialize_element,
    SerializeTupleStruct::serialize_field,
    SerializeTupleVariant::serialize_field,
);

impl ser::SerializeMap for &mut Probe<'_> {
    type Ok = ();
    type Error = Found;

    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Found> {
        key.serialize(&mut **self)
    }

    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Found> {
        self.nested("[value]".to_owned(), value)
    }

    fn end(self) -> Result<(), Found> {
        Ok(())
    }
}

macro_rules! fields {
    ($($trait:ident),* $(,)?) => {
        $(impl ser::$trait for &mut Probe<'_> {
            type Ok = ();
            type Error = Found;

            fn serialize_field<T: ?Sized + Serialize>(
                &mut self,
                key: &'static str,
                value: &T,
            ) -> Result<(), Found> {
                self.nested(key.to_owned(), value)
            }

            fn end(self) -> Result<(), Found> {
                Ok(())
            }
        })*
    };
}

fields!(SerializeStruct, SerializeStructVariant);
