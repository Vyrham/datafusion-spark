// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::datatypes::{DataType, FieldRef};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, internal_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions::string::upper::UpperFunc;
use datafusion_macros::user_doc;

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::nullability::{SparkNullability, spark_nullability};

/// Spark's `Upper` is a null-intolerant `UnaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `upper` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#upper>
#[user_doc(
    doc_section(label = "String Functions"),
    description = "Returns `str` with every character converted to uppercase, using \
        the full Unicode case mapping on code points, so the output can be longer \
        than the input (`ß` becomes `SS`). ASCII-only input takes a per-byte fast \
        path. NULL returns NULL, and an empty string returns an empty string. \
        Unlike DataFusion's `upper`, other atomic values (numbers, binary, dates) \
        are cast to a string first, so `upper(123)` is `123`, and `ucase` is an \
        alias. The mapping follows the locale-insensitive root rules, not Turkish \
        rules, so `i` becomes `I` and `İ` stays `İ`.",
    syntax_example = "upper(str)",
    alternative_syntax = "ucase(str)",
    sql_example = r#"```sql
> SELECT upper('SparkSql');
SPARKSQL
> SELECT ucase('SparkSql');
SPARKSQL
> SELECT upper('ß');
SS
> SELECT upper('ςαλατα');
ΣΑΛΑΤΑ
> SELECT upper(NULL);
NULL
```"#,
    argument(
        name = "str",
        description = "String expression. Other atomic values are cast to a string \
            first. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkUpper {
    input_types: SparkInputTypes,
    aliases: Vec<String>,
}

impl Default for SparkUpper {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkUpper {
    pub fn new() -> Self {
        Self {
            // Spark's `Upper.inputTypes`: `ImplicitCastInputTypes` with `StringType`,
            // so the analyzer casts other atomic inputs to STRING before the function
            // runs, and the kernel only has to handle strings.
            input_types: SparkInputTypes::new(
                vec![SparkInputType::String],
                Volatility::Immutable,
            ),
            aliases: vec![String::from("ucase")],
        }
    }
}

impl ScalarUDFImpl for SparkUpper {
    fn name(&self) -> &str {
        "upper"
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.input_types.coerce(self.name(), arg_types)
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let input_types = self.input_types.with_config(config)?;
        Some(ScalarUDF::from(Self {
            input_types,
            aliases: self.aliases.clone(),
        }))
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(NULLABILITY.return_field(
            self.name(),
            args.arg_fields[0].data_type().clone(),
            args.arg_fields,
        ))
    }

    spark_nullability!(NULLABILITY);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        // DataFusion's `upper` already implements Spark's kernel: the full Unicode
        // case mapping on code points (`char::to_uppercase`) with an ASCII fast
        // path, for `Utf8`, `LargeUtf8` and `Utf8View`, scalar and array, and it
        // preserves NULLs. Spark's `Upper` only adds the implicit cast to STRING
        // (handled by `SparkInputTypes` above) and the `ucase` alias, so delegate
        // to it instead of re-implementing the kernel.
        UpperFunc::new().invoke_with_args(args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::utils::test::test_scalar_function;
    use arrow::array::{LargeStringArray, StringArray, StringViewArray};
    use arrow::datatypes::Field;
    use datafusion_common::ScalarValue;
    use std::sync::Arc;

    #[test]
    fn test_return_field_keeps_input_type_and_nullability() {
        let func = SparkUpper::new();
        for (input_type, nullable) in [
            (DataType::Utf8, true),
            (DataType::LargeUtf8, false),
            (DataType::Utf8View, true),
        ] {
            let field = Arc::new(Field::new("input", input_type.clone(), nullable));
            let result = func
                .return_field_from_args(ReturnFieldArgs {
                    arg_fields: &[field],
                    scalar_arguments: &[],
                })
                .unwrap();
            assert_eq!(
                result.data_type(),
                &input_type,
                "return type should be the input's string type"
            );
            assert_eq!(
                result.is_nullable(),
                nullable,
                "return nullability should follow the input"
            );
        }
    }

    #[test]
    fn test_upper_scalar() -> Result<()> {
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "SparkSql".to_string()
            )))],
            Ok(Some("SPARKSQL")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // One-to-many mapping: the output is longer than the input.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "ß".to_string()
            )))],
            Ok(Some("SS")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // Final sigma maps to Σ, like medial sigma.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "ςαλατα".to_string()
            )))],
            Ok(Some("ΣΑΛΑΤΑ")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // Empty string returns an empty string.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "".to_string()
            )))],
            Ok(Some("")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // NULL returns NULL.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(None))],
            Ok(None),
            &str,
            DataType::Utf8,
            StringArray
        );
        // LargeUtf8 keeps its type.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::LargeUtf8(Some(
                "SparkSql".to_string()
            )))],
            Ok(Some("SPARKSQL")),
            &str,
            DataType::LargeUtf8,
            LargeStringArray
        );
        // Utf8View keeps its type.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8View(Some(
                "SparkSql".to_string()
            )))],
            Ok(Some("SPARKSQL")),
            &str,
            DataType::Utf8View,
            StringViewArray
        );
        Ok(())
    }
}
