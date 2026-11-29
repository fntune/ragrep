use anyhow::{Result, ensure};
use core_foundation::{
    base::{CFType, TCFType},
    data::CFData,
    dictionary::CFDictionary,
    string::{CFString, CFStringRef},
};
use security_framework::{
    base::Error,
    passwords::{delete_generic_password, get_generic_password},
};
use security_framework_sys::{
    access_control::kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
    base::{errSecItemNotFound, errSecSuccess},
    item::{kSecAttrAccount, kSecAttrService, kSecClass, kSecClassGenericPassword, kSecValueData},
    keychain_item::{SecItemAdd, SecItemCopyMatching, SecItemUpdate},
};
use serde_json::Value;

#[link(name = "Security", kind = "framework")]
unsafe extern "C" {
    static kSecAttrAccessible: CFStringRef;
}

const SERVICE: &str = "dev.ragrep.credentials";

pub fn read(reference: &str) -> Result<Value> {
    validate(reference)?;
    let data = match get_generic_password(SERVICE, reference) {
        Err(error) if error.code() == errSecItemNotFound => {
            anyhow::bail!("Connect the account or save its credentials in Settings.");
        }
        result => result?,
    };
    serde_json::from_slice(&data).map_err(Into::into)
}

pub fn stored(reference: &str) -> Result<bool> {
    validate(reference)?;
    // Omitting return-data asks Keychain only whether the item exists.
    let status = unsafe {
        let query = CFDictionary::<CFString, CFType>::from_CFType_pairs(&[
            (
                CFString::wrap_under_get_rule(kSecClass),
                CFString::wrap_under_get_rule(kSecClassGenericPassword).into_CFType(),
            ),
            (
                CFString::wrap_under_get_rule(kSecAttrService),
                CFString::new(SERVICE).into_CFType(),
            ),
            (
                CFString::wrap_under_get_rule(kSecAttrAccount),
                CFString::new(reference).into_CFType(),
            ),
        ]);
        SecItemCopyMatching(query.as_concrete_TypeRef(), std::ptr::null_mut())
    };
    if status == errSecSuccess {
        Ok(true)
    } else if status == errSecItemNotFound {
        Ok(false)
    } else {
        Err(Error::from_code(status).into())
    }
}

pub fn store(reference: &str, credentials: &Value) -> Result<()> {
    validate(reference)?;
    ensure!(credentials.is_object(), "Credentials must be an object.");
    let bytes = serde_json::to_vec(credentials)?;
    let data = CFData::from_buffer(&bytes).into_CFType();
    // Update only the data so existing items keep their access policy.
    unsafe {
        let mut query = vec![
            (
                CFString::wrap_under_get_rule(kSecClass),
                CFString::wrap_under_get_rule(kSecClassGenericPassword).into_CFType(),
            ),
            (
                CFString::wrap_under_get_rule(kSecAttrService),
                CFString::new(SERVICE).into_CFType(),
            ),
            (
                CFString::wrap_under_get_rule(kSecAttrAccount),
                CFString::new(reference).into_CFType(),
            ),
        ];
        let data_key = CFString::wrap_under_get_rule(kSecValueData);
        let attributes = CFDictionary::<CFString, CFType>::from_CFType_pairs(&query);
        let update = CFDictionary::from_CFType_pairs(&[(data_key.clone(), data.clone())]);
        let mut status = SecItemUpdate(
            attributes.as_concrete_TypeRef(),
            update.as_concrete_TypeRef(),
        );
        if status == errSecItemNotFound {
            query.push((data_key, data));
            query.push((
                CFString::wrap_under_get_rule(kSecAttrAccessible),
                CFString::wrap_under_get_rule(kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly)
                    .into_CFType(),
            ));
            status = SecItemAdd(
                CFDictionary::from_CFType_pairs(&query).as_concrete_TypeRef(),
                std::ptr::null_mut(),
            );
        }
        if status != errSecSuccess {
            return Err(Error::from_code(status).into());
        }
    }
    Ok(())
}

pub fn delete(reference: &str) -> Result<()> {
    validate(reference)?;
    match delete_generic_password(SERVICE, reference) {
        Err(error) if error.code() == errSecItemNotFound => Ok(()),
        result => result.map_err(Into::into),
    }
}

fn validate(reference: &str) -> Result<()> {
    ensure!(
        !reference.is_empty() && reference.len() <= 512 && !reference.chars().any(char::is_control),
        "Invalid credential reference."
    );
    Ok(())
}
