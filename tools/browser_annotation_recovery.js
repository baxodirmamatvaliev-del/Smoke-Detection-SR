// Lokal tabdagi storage va joriy qutilarni JSON qilib yuklab oladi; annotatsiya yoki storage'ni o'zgartirmaydi.
(() => {
  if (!/^http:\/\/(127\.0\.0\.1|localhost):51410$/.test(location.origin)) {
    throw Error('Run only in the existing company annotation tab on port 51410');
  }
  const image = typeof data !== 'undefined' && typeof index !== 'undefined' ? data?.images?.[index] : null;
  const snapshot = {
    schema: 'company_annotation_browser_recovery_v1',
    captured_at: new Date().toISOString(),
    origin: location.origin,
    localStorage: Object.fromEntries(Object.entries(localStorage)),
    sessionStorage: Object.fromEntries(Object.entries(sessionStorage)),
    working: image && typeof boxes !== 'undefined' ? {
      file: image.file,
      sha256: image.sha256,
      boxes: structuredClone(boxes),
      dirty: typeof dirty !== 'undefined' ? dirty : null,
      revision: typeof revision !== 'undefined' ? revision : null,
      image_state: document.getElementById('state')?.value,
      reviewer: document.getElementById('reviewer')?.value,
    } : null,
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(snapshot, null, 2)], {type: 'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'company_annotation_browser_recovery.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return {localKeys: Object.keys(snapshot.localStorage).length, sessionKeys: Object.keys(snapshot.sessionStorage).length, currentImage: image?.file};
})();
