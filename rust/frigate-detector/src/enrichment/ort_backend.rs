//! ONNX Runtime implementation of the session backend.

use std::path::Path;

use ort::environment::Environment;
use ort::session::{Session, SessionInputs};
use ort::value::{DynValue, Tensor};

use super::protocol::TensorSpec;
use super::store::{LoadedSession, SessionBackend};
use super::tensor::{
    NativeInput, NativeOutput, bytes_to_ort_tensor, ort_value_to_bytes, ort_value_to_native_f32,
    outlet_meta,
};
use crate::config::ProviderOptions;
use crate::engine::load_enrichment_session;

/// Builds sessions in the detector process's shared ONNX Runtime environment.
pub(super) struct OrtBackend {
    pub(super) env: Environment,
    pub(super) options: ProviderOptions,
}

impl SessionBackend<Session> for OrtBackend {
    fn load(
        &self,
        path: &Path,
        device: &str,
        model_type: &str,
    ) -> Result<LoadedSession<Session>, String> {
        let loaded = load_enrichment_session(&self.env, path, device, model_type, &self.options)?;
        let inputs = loaded.session.inputs().iter().map(outlet_meta).collect();
        let outputs = loaded.session.outputs().iter().map(outlet_meta).collect();

        Ok(LoadedSession {
            session: loaded.session,
            device: loaded.device.to_string(),
            inputs,
            outputs,
        })
    }

    fn run(
        &self,
        session: &mut Session,
        inputs: &[TensorSpec],
        payload: &[u8],
    ) -> Result<(Vec<TensorSpec>, Vec<u8>), String> {
        let mut offset = 0usize;
        let mut ort_inputs: Vec<(String, DynValue)> = Vec::with_capacity(inputs.len());

        for spec in inputs {
            let end = offset
                .checked_add(spec.bytes)
                .ok_or_else(|| "input payload offset overflowed".to_string())?;
            let raw = payload.get(offset..end).ok_or_else(|| {
                format!(
                    "input {:?} requires bytes {offset}..{end}, payload has {} bytes",
                    spec.name,
                    payload.len()
                )
            })?;
            offset = end;

            let tensor = bytes_to_ort_tensor(spec, raw)?;
            ort_inputs.push((spec.name.clone(), tensor));
        }

        let outputs = session
            .run(SessionInputs::from(ort_inputs))
            .map_err(|e| format!("inference failed: {e}"))?;

        let mut out_specs = Vec::with_capacity(outputs.len());
        let mut out_payload = Vec::new();
        for (name, value) in outputs.iter() {
            out_specs.push(ort_value_to_bytes(name, &value, &mut out_payload)?);
        }

        Ok((out_specs, out_payload))
    }

    fn run_native(
        &self,
        session: &mut Session,
        inputs: Vec<NativeInput>,
    ) -> Result<Vec<NativeOutput>, String> {
        let fail = |e: ort::Error| e.to_string();
        let mut ort_inputs: Vec<(String, DynValue)> = Vec::with_capacity(inputs.len());

        for input in inputs {
            let (name, tensor) = match input {
                NativeInput::F32 { name, shape, data } => (
                    name,
                    Tensor::from_array((shape, data)).map_err(fail)?.into_dyn(),
                ),
                NativeInput::I64 { name, shape, data } => (
                    name,
                    Tensor::from_array((shape, data)).map_err(fail)?.into_dyn(),
                ),
            };
            ort_inputs.push((name, tensor));
        }

        let outputs = session
            .run(SessionInputs::from(ort_inputs))
            .map_err(|e| format!("inference failed: {e}"))?;

        outputs
            .iter()
            .map(|(name, value)| ort_value_to_native_f32(name, &value))
            .collect()
    }
}
