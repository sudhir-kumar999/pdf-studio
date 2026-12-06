import { useEffect, useState } from 'react';
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Button,
  Checkbox,
  Chip,
  FormControlLabel,
  Stack,
  Switch,
  TextField,
  Typography,
} from '@mui/material';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import LockOutlinedIcon from '@mui/icons-material/LockOutlined';
import LockOpenOutlinedIcon from '@mui/icons-material/LockOpenOutlined';
import CleaningServicesOutlinedIcon from '@mui/icons-material/CleaningServicesOutlined';
import { detectPdfPii, fetchPdfMetadata } from '../api/client';
import { useEditorStore } from '../store/useEditorStore';
import type { PdfPiiItem } from '../types';

interface SecurityTabPanelProps {
  fileId: string;
  isEncrypted: boolean;
  onEditOperation: (op: string, payload: Record<string, unknown>, label: string) => Promise<void>;
}

export function SecurityTabPanel({
  fileId,
  isEncrypted,
  onEditOperation,
}: SecurityTabPanelProps) {
  const [userPw, setUserPw] = useState('');
  const [ownerPw, setOwnerPw] = useState('');
  const [allowPrint, setAllowPrint] = useState(true);
  const [allowCopy, setAllowCopy] = useState(true);
  const [allowModify, setAllowModify] = useState(true);
  const [allowAnnotate, setAllowAnnotate] = useState(true);

  const [unlockPw, setUnlockPw] = useState('');
  const [redactSearch, setRedactSearch] = useState('');
  const [redactColor, setRedactColor] = useState('#000000');
  const [piiItems, setPiiItems] = useState<PdfPiiItem[]>([]);
  const [selectedPiiIds, setSelectedPiiIds] = useState<string[]>([]);
  const [piiBusy, setPiiBusy] = useState(false);
  const [piiScanned, setPiiScanned] = useState(false);

  const [title, setTitle] = useState('');
  const [author, setAuthor] = useState('');
  const [subject, setSubject] = useState('');
  const [keywords, setKeywords] = useState('');
  const [xmp, setXmp] = useState('');
  const [unlockOpen, setUnlockOpen] = useState(isEncrypted);
  const [encryptOpen, setEncryptOpen] = useState(!isEncrypted);

  const busyMessage = useEditorStore((s) => s.busyMessage);

  useEffect(() => {
    if (isEncrypted) {
      setUnlockOpen(true);
      setEncryptOpen(false);
    }
  }, [isEncrypted]);

  useEffect(() => {
    if (isEncrypted) return;
    let cancelled = false;
    fetchPdfMetadata(fileId)
      .then((res) => {
        if (cancelled) return;
        setTitle(res.metadata.title || '');
        setAuthor(res.metadata.author || '');
        setSubject(res.metadata.subject || '');
        setKeywords(res.metadata.keywords || '');
        setXmp(res.xmp || '');
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [fileId, isEncrypted]);

  return (
    <Stack spacing={1} data-testid="security-tab-content">
      {isEncrypted && (
        <Alert severity="warning" data-testid="encrypted-security-alert" sx={{ fontSize: '0.8rem' }}>
          This PDF version is AES-256 encrypted. Unlock it below to edit further or download it as-is.
        </Alert>
      )}

      {/* 1. Remove / Unlock Password */}
      <Accordion
        expanded={unlockOpen}
        onChange={(_, exp) => setUnlockOpen(exp)}
        disableGutters
        variant="outlined"
      >
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Stack direction="row" spacing={1} alignItems="center">
            <LockOpenOutlinedIcon fontSize="small" color="primary" />
            <Typography variant="subtitle2" fontWeight={700}>
              Remove Password / Unlock
            </Typography>
          </Stack>
        </AccordionSummary>
        <AccordionDetails>
          <Stack spacing={1.25}>
            <TextField
              size="small"
              type="password"
              label="Current password"
              value={unlockPw}
              onChange={(e) => setUnlockPw(e.target.value)}
              inputProps={{ 'data-testid': 'unlock-password-input' }}
            />
            <Button
              size="small"
              variant="contained"
              disabled={!unlockPw || Boolean(busyMessage)}
              data-testid="remove-password-btn"
              onClick={() =>
                onEditOperation('decrypt', { password: unlockPw }, 'Removed PDF password')
              }
            >
              Remove Password
            </Button>
          </Stack>
        </AccordionDetails>
      </Accordion>

      {/* 2. Add Password (AES-256) & Permissions */}
      <Accordion
        expanded={encryptOpen}
        onChange={(_, exp) => setEncryptOpen(exp)}
        disableGutters
        variant="outlined"
      >
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Stack direction="row" spacing={1} alignItems="center">
            <LockOutlinedIcon fontSize="small" color="primary" />
            <Typography variant="subtitle2" fontWeight={700}>
              Password (AES-256) &amp; Permissions
            </Typography>
          </Stack>
        </AccordionSummary>
        <AccordionDetails>
          <Stack spacing={1}>
            <TextField
              size="small"
              type="password"
              label="Open password (User)"
              value={userPw}
              onChange={(e) => setUserPw(e.target.value)}
              inputProps={{ 'data-testid': 'encrypt-user-pw-input' }}
            />
            <TextField
              size="small"
              type="password"
              label="Permissions password (Owner, opt.)"
              value={ownerPw}
              onChange={(e) => setOwnerPw(e.target.value)}
              inputProps={{ 'data-testid': 'encrypt-owner-pw-input' }}
            />
            <Stack direction="row" flexWrap="wrap">
              <FormControlLabel
                control={<Switch size="small" checked={allowPrint} onChange={(e) => setAllowPrint(e.target.checked)} />}
                label={<Typography variant="caption">Print</Typography>}
              />
              <FormControlLabel
                control={<Switch size="small" checked={allowCopy} onChange={(e) => setAllowCopy(e.target.checked)} />}
                label={<Typography variant="caption">Copy</Typography>}
              />
              <FormControlLabel
                control={<Switch size="small" checked={allowModify} onChange={(e) => setAllowModify(e.target.checked)} />}
                label={<Typography variant="caption">Modify</Typography>}
              />
              <FormControlLabel
                control={<Switch size="small" checked={allowAnnotate} onChange={(e) => setAllowAnnotate(e.target.checked)} />}
                label={<Typography variant="caption">Annotate</Typography>}
              />
            </Stack>
            <Button
              size="small"
              variant="contained"
              disabled={(!userPw && !ownerPw) || Boolean(busyMessage) || isEncrypted}
              data-testid="encrypt-pdf-btn"
              onClick={() =>
                onEditOperation(
                  'encrypt',
                  {
                    user_pw: userPw,
                    owner_pw: ownerPw,
                    allow_print: allowPrint,
                    allow_copy: allowCopy,
                    allow_modify: allowModify,
                    allow_annotate: allowAnnotate,
                  },
                  'Protected PDF with AES-256 encryption',
                )
              }
            >
              Protect with AES-256
            </Button>
          </Stack>
        </AccordionDetails>
      </Accordion>

      {/* 3. Permanent Redaction */}
      <Accordion disableGutters variant="outlined">
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Typography variant="subtitle2" fontWeight={700}>
            Permanent Redaction
          </Typography>
        </AccordionSummary>
        <AccordionDetails>
          <Stack spacing={1.25}>
            <Stack direction="row" spacing={1}>
              <TextField
                size="small"
                fullWidth
                label="Text to permanently redact"
                value={redactSearch}
                onChange={(e) => setRedactSearch(e.target.value)}
                inputProps={{ 'data-testid': 'redact-search-input' }}
              />
              <TextField
                size="small"
                type="color"
                label="Fill"
                value={redactColor}
                onChange={(e) => setRedactColor(e.target.value)}
                sx={{ width: 80 }}
              />
            </Stack>
            <Button
              size="small"
              variant="contained"
              color="error"
              disabled={!redactSearch.trim() || Boolean(busyMessage) || isEncrypted}
              data-testid="apply-redact-btn"
              onClick={() =>
                onEditOperation(
                  'redact',
                  { search_text: redactSearch.trim(), fill_color: redactColor },
                  `Permanently redacted "${redactSearch.trim()}"`,
                )
              }
            >
              Redact Permanently
            </Button>

            <Box sx={{ pt: 1, borderTop: '1px dashed', borderColor: 'divider' }}>
              <Stack spacing={1}>
                <Button
                  size="small"
                  variant="outlined"
                  color="warning"
                  disabled={piiBusy || Boolean(busyMessage) || isEncrypted}
                  data-testid="detect-pii-btn"
                  onClick={async () => {
                    setPiiBusy(true);
                    try {
                      const items = await detectPdfPii(fileId);
                      setPiiItems(items);
                      setSelectedPiiIds(items.map((it) => it.id));
                      setPiiScanned(true);
                    } finally {
                      setPiiBusy(false);
                    }
                  }}
                >
                  {piiBusy ? 'Scanning...' : 'Auto-Detect Sensitive Info (Aadhaar, PAN, Email, Phone)'}
                </Button>

                {piiScanned && piiItems.length === 0 && (
                  <Alert severity="info" sx={{ py: 0.25, fontSize: '0.75rem' }}>
                    No Aadhaar, PAN, email, phone, or card patterns detected.
                  </Alert>
                )}

                {piiItems.length > 0 && (
                  <Stack spacing={0.5} data-testid="pii-results-list">
                    <Box sx={{ maxHeight: 160, overflowY: 'auto', border: 1, borderColor: 'divider', borderRadius: 1, p: 0.5 }}>
                      {piiItems.map((it) => {
                        const checked = selectedPiiIds.includes(it.id);
                        return (
                          <FormControlLabel
                            key={it.id}
                            sx={{ display: 'flex', m: 0 }}
                            control={
                              <Checkbox
                                size="small"
                                checked={checked}
                                onChange={(e) =>
                                  setSelectedPiiIds((prev) =>
                                    e.target.checked ? [...prev, it.id] : prev.filter((id) => id !== it.id),
                                  )
                                }
                              />
                            }
                            label={
                              <Stack direction="row" spacing={0.5} alignItems="center">
                                <Chip size="small" label={it.category.toUpperCase()} sx={{ height: 18, fontSize: '0.65rem' }} />
                                <Typography variant="caption">
                                  {it.masked_value} (P.{it.page})
                                </Typography>
                              </Stack>
                            }
                          />
                        );
                      })}
                    </Box>
                    <Button
                      size="small"
                      variant="contained"
                      color="error"
                      disabled={selectedPiiIds.length === 0 || Boolean(busyMessage) || isEncrypted}
                      data-testid="redact-pii-btn"
                      onClick={async () => {
                        const chosen = piiItems
                          .filter((it) => selectedPiiIds.includes(it.id))
                          .map((it) => ({ page: it.page, box: it.bbox }));
                        await onEditOperation(
                          'redact',
                          { items: chosen, fill_color: redactColor },
                          `Permanently redacted ${chosen.length} sensitive item(s)`,
                        );
                        setPiiItems([]);
                        setSelectedPiiIds([]);
                        setPiiScanned(false);
                      }}
                    >
                      Permanently Redact Selected ({selectedPiiIds.length})
                    </Button>
                  </Stack>
                )}
              </Stack>
            </Box>
          </Stack>
        </AccordionDetails>
      </Accordion>

      {/* 4. Scrub Hidden Data */}
      <Accordion disableGutters variant="outlined">
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Stack direction="row" spacing={1} alignItems="center">
            <CleaningServicesOutlinedIcon fontSize="small" color="primary" />
            <Typography variant="subtitle2" fontWeight={700}>
              Scrub Hidden Data
            </Typography>
          </Stack>
        </AccordionSummary>
        <AccordionDetails>
          <Button
            size="small"
            variant="outlined"
            color="warning"
            fullWidth
            disabled={Boolean(busyMessage) || isEncrypted}
            data-testid="scrub-pdf-btn"
            onClick={() =>
              onEditOperation('scrub', { reset_fields: false }, 'Scrubbed metadata & hidden data')
            }
          >
            Scrub Metadata, XMP &amp; Hidden Data
          </Button>
        </AccordionDetails>
      </Accordion>

      {/* 5. Metadata & XMP Editor */}
      <Accordion disableGutters variant="outlined">
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Typography variant="subtitle2" fontWeight={700}>
            Metadata &amp; XMP Editor
          </Typography>
        </AccordionSummary>
        <AccordionDetails>
          <Stack spacing={1}>
            <TextField
              size="small"
              label="Title"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              inputProps={{ 'data-testid': 'meta-title-input' }}
            />
            <TextField
              size="small"
              label="Author"
              value={author}
              onChange={(e) => setAuthor(e.target.value)}
              inputProps={{ 'data-testid': 'meta-author-input' }}
            />
            <TextField
              size="small"
              label="Subject"
              value={subject}
              onChange={(e) => setSubject(e.target.value)}
            />
            <TextField
              size="small"
              label="Keywords"
              value={keywords}
              onChange={(e) => setKeywords(e.target.value)}
            />
            <TextField
              size="small"
              multiline
              minRows={2}
              maxRows={4}
              label="XMP XML (optional)"
              value={xmp}
              onChange={(e) => setXmp(e.target.value)}
              inputProps={{ 'data-testid': 'meta-xmp-input' }}
            />
            <Button
              size="small"
              variant="contained"
              disabled={Boolean(busyMessage) || isEncrypted}
              data-testid="save-metadata-btn"
              onClick={() =>
                onEditOperation(
                  'set_metadata',
                  {
                    metadata: { title, author, subject, keywords },
                    xmp,
                  },
                  'Updated PDF metadata & XMP',
                )
              }
            >
              Save Metadata
            </Button>
          </Stack>
        </AccordionDetails>
      </Accordion>
    </Stack>
  );
}
