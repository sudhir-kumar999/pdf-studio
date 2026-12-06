import { useCallback, useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import {
  Alert,
  AppBar,
  Backdrop,
  BottomNavigation,
  BottomNavigationAction,
  Box,
  Button,
  CircularProgress,
  Drawer,
  IconButton,
  Paper,
  Stack,
  Toolbar,
  Tooltip,
  Typography,
  useMediaQuery,
} from '@mui/material';
import CloudUploadOutlinedIcon from '@mui/icons-material/CloudUploadOutlined';
import DarkModeOutlinedIcon from '@mui/icons-material/DarkModeOutlined';
import DeleteForeverOutlinedIcon from '@mui/icons-material/DeleteForeverOutlined';
import DownloadOutlinedIcon from '@mui/icons-material/DownloadOutlined';
import HelpOutlineOutlinedIcon from '@mui/icons-material/HelpOutlineOutlined';
import ImageOutlinedIcon from '@mui/icons-material/ImageOutlined';
import LightModeOutlinedIcon from '@mui/icons-material/LightModeOutlined';
import PictureAsPdfOutlinedIcon from '@mui/icons-material/PictureAsPdfOutlined';
import RedoIcon from '@mui/icons-material/Redo';
import TuneOutlinedIcon from '@mui/icons-material/TuneOutlined';
import UndoIcon from '@mui/icons-material/Undo';
import { AppModeTabs } from '../AppModeTabs';
import {
  ApiError,
  commitImageLayers,
  convertImageToPdf,
  deleteAllSessionFiles,
  fetchSignedImageDownloadUrl,
  uploadImageFile,
} from '../../api/client';
import { useEditorStore } from '../../store/useEditorStore';
import type {
  ImageCanvasLayer,
  ImageOcrBox,
  ImageVersion,
  NormalizedRect,
} from '../../types';
import { FooterNotice } from '../FooterNotice';
import { ImageCanvas } from './ImageCanvas';
import { IMAGE_DISCLAIMER_TEXT, ImageControlsPanel } from './ImageControlsPanel';

export function ImageEditorWorkspace() {
  const themeMode = useEditorStore((s) => s.themeMode);
  const toggleTheme = useEditorStore((s) => s.toggleTheme);
  const setHelpOpen = useEditorStore((s) => s.setHelpOpen);
  const pendingStudioImage = useEditorStore((s) => s.pendingStudioImage);
  const setPendingStudioImage = useEditorStore((s) => s.setPendingStudioImage);
  const loadInitialVersion = useEditorStore((s) => s.loadInitialVersion);
  const resetDocument = useEditorStore((s) => s.resetDocument);
  const showToast = useEditorStore((s) => s.showToast);

  const isMobile = useMediaQuery('(max-width:899px)');
  const queryClient = useQueryClient();
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [history, setHistory] = useState<ImageVersion[]>([]);
  const [historyIndex, setHistoryIndex] = useState(-1);
  const [imageName, setImageName] = useState('image.png');
  const [dragging, setDragging] = useState(false);
  const [busyMessage, setBusyMessage] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [mobileSheetOpen, setMobileSheetOpen] = useState(false);

  const [ocrBoxes, setOcrBoxes] = useState<ImageOcrBox[]>([]);
  const [selectedOcrBox, setSelectedOcrBox] = useState<ImageOcrBox | null>(null);
  const [layers, setLayers] = useState<ImageCanvasLayer[]>([]);
  const [selectedLayerId, setSelectedLayerId] = useState<string | null>(null);
  const [cropMode, setCropMode] = useState(false);
  const [cropBox, setCropBox] = useState<NormalizedRect>({
    x: 0.08,
    y: 0.08,
    width: 0.84,
    height: 0.84,
  });
  const [regionMode, setRegionMode] = useState(false);
  const [regionBox, setRegionBox] = useState<NormalizedRect>({
    x: 0.2,
    y: 0.2,
    width: 0.35,
    height: 0.25,
  });

  const currentImage = historyIndex >= 0 ? history[historyIndex] : undefined;
  const originalImage = history.length > 0 ? history[0] : undefined;

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isInput =
        target &&
        (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable);
      if (isInput) return;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) {
          setHistoryIndex((idx) => (idx < history.length - 1 ? idx + 1 : idx));
        } else {
          setHistoryIndex((idx) => (idx > 0 ? idx - 1 : idx));
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        setHistoryIndex((idx) => (idx < history.length - 1 ? idx + 1 : idx));
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'd' && selectedLayerId) {
        e.preventDefault();
        const srcLayer = layers.find((l) => l.id === selectedLayerId);
        if (srcLayer) {
          const dupId = `${srcLayer.kind}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
          setLayers((prev) => [
            ...prev,
            { ...srcLayer, id: dupId, x: Math.min(0.85, srcLayer.x + 0.03), y: Math.min(0.85, srcLayer.y + 0.03) },
          ]);
          setSelectedLayerId(dupId);
        }
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && selectedLayerId) {
        e.preventDefault();
        setLayers((prev) => prev.filter((l) => l.id !== selectedLayerId));
        setSelectedLayerId(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [history.length, layers, selectedLayerId]);

  useEffect(() => {
    if (pendingStudioImage) {
      setHistory([pendingStudioImage]);
      setHistoryIndex(0);
      setImageName('from-image-tools.png');
      setOcrBoxes([]);
      setSelectedOcrBox(null);
      setLayers([]);
      setPendingStudioImage(null);
    }
  }, [pendingStudioImage, setPendingStudioImage]);
  const canUndo = historyIndex > 0;
  const canRedo = historyIndex >= 0 && historyIndex < history.length - 1;

  const pushImageVersion = useCallback((next: ImageVersion, label?: string) => {
    setHistory((prev) => {
      const sliced = prev.slice(0, historyIndex + 1);
      sliced.push(next);
      setHistoryIndex(sliced.length - 1);
      return sliced;
    });
    setOcrBoxes([]);
    setSelectedOcrBox(null);
    setCropMode(false);
    setRegionMode(false);
    if (label) showToast(label, 'success');
  }, [historyIndex, showToast]);

  const handleUndo = useCallback(() => {
    if (!canUndo) return;
    setHistoryIndex((i) => Math.max(0, i - 1));
    setOcrBoxes([]);
    setSelectedOcrBox(null);
  }, [canUndo]);

  const handleRedo = useCallback(() => {
    if (!canRedo) return;
    setHistoryIndex((i) => Math.min(history.length - 1, i + 1));
    setOcrBoxes([]);
    setSelectedOcrBox(null);
  }, [canRedo, history.length]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey;
      if (mod && e.key.toLowerCase() === 'z' && !e.shiftKey) {
        e.preventDefault();
        handleUndo();
      } else if (mod && (e.key.toLowerCase() === 'y' || (e.shiftKey && e.key.toLowerCase() === 'z'))) {
        e.preventDefault();
        handleRedo();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleUndo, handleRedo]);

  const handleUploadImage = async (file: File) => {
    try {
      setBusyMessage(`Uploading "${file.name}"...`);
      const ver = await uploadImageFile(file);
      setHistory([ver]);
      setHistoryIndex(0);
      setImageName(file.name);
      setOcrBoxes([]);
      setSelectedOcrBox(null);
      setLayers([]);
      setSelectedLayerId(null);
      showToast(`Loaded "${file.name}" (${ver.width}×${ver.height})`, 'success');
    } catch (err) {
      showToast(err instanceof ApiError ? err.message : 'Image upload failed.', 'error');
    } finally {
      setBusyMessage(null);
    }
  };

  const ensureLayersCommitted = async (): Promise<ImageVersion | undefined> => {
    if (!currentImage) return undefined;
    if (layers.length === 0) return currentImage;
    const baked = await commitImageLayers(currentImage.image_id, layers);
    setLayers([]);
    setSelectedLayerId(null);
    pushImageVersion(baked);
    return baked;
  };

  const handleApplyLayers = async () => {
    if (!currentImage || layers.length === 0) return;
    try {
      setBusyMessage('Compositing layers onto image...');
      const next = await commitImageLayers(currentImage.image_id, layers);
      setLayers([]);
      setSelectedLayerId(null);
      pushImageVersion(next, 'Baked layers onto image');
    } catch (err) {
      showToast(err instanceof ApiError ? err.message : 'Failed to apply layers.', 'error');
    } finally {
      setBusyMessage(null);
    }
  };

  const handleExportImage = async (format: 'png' | 'jpg' | 'webp' = 'png', quality = 92) => {
    if (!currentImage) return;
    try {
      setBusyMessage(`Preparing ${format.toUpperCase()} download...`);
      const ready = await ensureLayersCommitted();
      if (!ready) return;
      const url = await fetchSignedImageDownloadUrl(ready.image_id, format, quality);
      const a = document.createElement('a');
      a.href = url;
      const stem = imageName.replace(/\.[^.]+$/, '') || 'edited-image';
      a.download = `${stem}.${format}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      showToast(`Exported ${format.toUpperCase()}.`, 'success');
    } catch (err) {
      showToast(err instanceof ApiError ? err.message : 'Download failed.', 'error');
    } finally {
      setBusyMessage(null);
    }
  };

  const handleSendToPdfEditor = async () => {
    if (!currentImage) return;
    try {
      setBusyMessage('Converting image to PDF...');
      const ready = await ensureLayersCommitted();
      if (!ready) return;
      const pdfVer = await convertImageToPdf(ready.image_id);
      const pdfName = `${imageName.replace(/\.[^.]+$/, '') || 'image'}.pdf`;
      loadInitialVersion(pdfVer, pdfName);
      showToast('Converted image to PDF and opened PDF Editor.', 'success');
    } catch (err) {
      showToast(err instanceof ApiError ? err.message : 'PDF conversion failed.', 'error');
    } finally {
      setBusyMessage(null);
    }
  };

  const handleDeleteNow = async () => {
    if (deleting) return;
    setDeleting(true);
    try {
      await queryClient.cancelQueries();
      await deleteAllSessionFiles();
      queryClient.clear();
      setHistory([]);
      setHistoryIndex(-1);
      setOcrBoxes([]);
      setSelectedOcrBox(null);
      setLayers([]);
      resetDocument();
      showToast('All session files permanently deleted from server.', 'success');
    } catch (err) {
      if (err instanceof ApiError && (err.code === 'INVALID_SESSION' || err.code === 'FILE_NOT_FOUND')) {
        queryClient.clear();
        setHistory([]);
        setHistoryIndex(-1);
        setOcrBoxes([]);
        setSelectedOcrBox(null);
        setLayers([]);
        resetDocument();
        showToast('All uploaded files cleared.', 'info');
        return;
      }
      showToast(err instanceof ApiError ? err.message : 'Delete failed.', 'error');
    } finally {
      setDeleting(false);
    }
  };

  const selectedLayer = layers.find((l) => l.id === selectedLayerId) ?? null;

  return (
    <Box
      data-testid="image-editor-workspace"
      sx={{
        height: '100dvh',
        maxWidth: '100vw',
        overflowX: 'clip',
        display: 'flex',
        flexDirection: 'column',
        bgcolor: 'background.default',
      }}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.webp"
        data-testid="image-upload-input"
        style={{ display: 'none' }}
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleUploadImage(f);
          e.target.value = '';
        }}
      />

      {/* Top Navigation Bar */}
      <AppBar position="static" color="inherit" elevation={1} sx={{ borderBottom: 1, borderColor: 'divider' }}>
        <Toolbar sx={{ gap: 1, minHeight: 56, px: { xs: 1, sm: 2 }, flexWrap: 'wrap' }}>
          <AppModeTabs />

          <Box sx={{ flex: 1 }} />

          <Button
            size="small"
            variant="outlined"
            startIcon={<CloudUploadOutlinedIcon />}
            onClick={() => fileInputRef.current?.click()}
            sx={{ minHeight: 40 }}
          >
            {currentImage ? 'New Image' : 'Upload Image'}
          </Button>

          {currentImage && (
            <>
              <Tooltip title="Undo (Ctrl+Z)">
                <span>
                  <IconButton
                    size="small"
                    disabled={!canUndo}
                    data-testid="img-undo-btn"
                    onClick={handleUndo}
                    sx={{ minWidth: 44, minHeight: 44 }}
                  >
                    <UndoIcon fontSize="small" />
                  </IconButton>
                </span>
              </Tooltip>
              <Tooltip title="Redo (Ctrl+Y)">
                <span>
                  <IconButton
                    size="small"
                    disabled={!canRedo}
                    data-testid="img-redo-btn"
                    onClick={handleRedo}
                    sx={{ minWidth: 44, minHeight: 44 }}
                  >
                    <RedoIcon fontSize="small" />
                  </IconButton>
                </span>
              </Tooltip>

              {!isMobile && (
                <Button
                  size="small"
                  variant="contained"
                  startIcon={<DownloadOutlinedIcon />}
                  data-testid="img-topbar-download-btn"
                  onClick={() => void handleExportImage('png', 92)}
                  sx={{ minHeight: 40 }}
                >
                  Download
                </Button>
              )}

              <Tooltip title="Delete my uploaded files now">
                <IconButton
                  color="error"
                  size="small"
                  data-testid="img-delete-now-btn"
                  aria-label="Delete my image files now"
                  disabled={deleting}
                  onClick={() => void handleDeleteNow()}
                  sx={{ minWidth: 44, minHeight: 44 }}
                >
                  <DeleteForeverOutlinedIcon fontSize="small" />
                </IconButton>
              </Tooltip>
            </>
          )}

          <Tooltip title="Help & Privacy">
            <IconButton
              size="small"
              aria-label="Help and Privacy"
              onClick={() => setHelpOpen(true)}
              sx={{ minWidth: 44, minHeight: 44 }}
            >
              <HelpOutlineOutlinedIcon fontSize="small" />
            </IconButton>
          </Tooltip>
          <Tooltip title={themeMode === 'light' ? 'Dark mode' : 'Light mode'}>
            <IconButton
              size="small"
              aria-label="Toggle theme"
              onClick={toggleTheme}
              sx={{ minWidth: 44, minHeight: 44 }}
            >
              {themeMode === 'light' ? <DarkModeOutlinedIcon fontSize="small" /> : <LightModeOutlinedIcon fontSize="small" />}
            </IconButton>
          </Tooltip>
        </Toolbar>
      </AppBar>

      {/* Main Content */}
      {!currentImage ? (
        <Box
          sx={{
            flex: 1,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            p: { xs: 2, sm: 4 },
          }}
        >
          <Paper
            elevation={dragging ? 6 : 2}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              const f = e.dataTransfer.files?.[0];
              if (f) void handleUploadImage(f);
            }}
            sx={{
              width: '100%',
              maxWidth: 560,
              p: { xs: 3, sm: 5 },
              textAlign: 'center',
              border: 2,
              borderStyle: 'dashed',
              borderColor: dragging ? 'primary.main' : 'divider',
              borderRadius: 3,
            }}
          >
            <ImageOutlinedIcon color="primary" sx={{ fontSize: 56, mb: 1.5 }} />
            <Typography variant="h5" fontWeight={700} gutterBottom>
              Image Editor (Text, AI Translate &amp; Filters)
            </Typography>
            <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
              Upload JPG, PNG, or WebP (max 5 MB, max 4000 px). Detect &amp; replace text with
              Noto fonts, translate with Gemini AI, crop, filter, or convert to PDF.
            </Typography>
            <Alert severity="warning" sx={{ mb: 2.5, textAlign: 'left' }} data-testid="image-disclaimer-banner">
              {IMAGE_DISCLAIMER_TEXT}
            </Alert>
            <Button
              variant="contained"
              size="large"
              startIcon={<CloudUploadOutlinedIcon />}
              data-testid="image-choose-btn"
              onClick={() => fileInputRef.current?.click()}
              sx={{ minHeight: 48, px: 3 }}
            >
              Choose Image (JPG / PNG / WebP)
            </Button>
          </Paper>
        </Box>
      ) : (
        <Box sx={{ flex: 1, display: 'flex', minHeight: 0, overflow: 'hidden' }}>
          <ImageCanvas
            imageId={currentImage.image_id}
            originalImageId={originalImage?.image_id ?? null}
            imageWidth={currentImage.width}
            imageHeight={currentImage.height}
            ocrBoxes={ocrBoxes}
            selectedOcrBoxId={selectedOcrBox?.box_id ?? null}
            onSelectOcrBox={(box) => {
              setSelectedOcrBox(box);
              if (isMobile) setMobileSheetOpen(true);
            }}
            layers={layers}
            selectedLayerId={selectedLayerId}
            onSelectLayer={setSelectedLayerId}
            onUpdateLayer={(id, patch) =>
              setLayers((prev) => prev.map((l) => (l.id === id ? { ...l, ...patch } : l)))
            }
            cropMode={cropMode}
            cropBox={cropBox}
            onChangeCropBox={setCropBox}
            regionMode={regionMode}
            regionBox={regionBox}
            onChangeRegionBox={setRegionBox}
          />

          {!isMobile && (
            <Paper
              square
              elevation={2}
              sx={{
                width: 340,
                borderLeft: 1,
                borderColor: 'divider',
                display: 'flex',
                flexDirection: 'column',
              }}
            >
              <ImageControlsPanel
                image={currentImage}
                ocrBoxes={ocrBoxes}
                onSetOcrBoxes={setOcrBoxes}
                selectedOcrBox={selectedOcrBox}
                onSelectOcrBox={setSelectedOcrBox}
                layers={layers}
                selectedLayer={selectedLayer}
                onAddLayer={(layer) => {
                  setLayers((prev) => [...prev, layer]);
                  setSelectedLayerId(layer.id);
                }}
                onUpdateLayer={(id, patch) =>
                  setLayers((prev) => prev.map((l) => (l.id === id ? { ...l, ...patch } : l)))
                }
                onDeleteLayer={(id) => {
                  setLayers((prev) => prev.filter((l) => l.id !== id));
                  if (selectedLayerId === id) setSelectedLayerId(null);
                }}
                onApplyLayers={handleApplyLayers}
                cropMode={cropMode}
                onSetCropMode={setCropMode}
                cropBox={cropBox}
                regionMode={regionMode}
                onSetRegionMode={setRegionMode}
                regionBox={regionBox}
                onPushImageVersion={pushImageVersion}
                onExportImage={handleExportImage}
                onSendToPdfEditor={handleSendToPdfEditor}
                onBusyChange={setBusyMessage}
              />
            </Paper>
          )}
        </Box>
      )}

      {currentImage && isMobile && (
        <>
          <Paper elevation={4} sx={{ borderTop: 1, borderColor: 'divider' }}>
            <BottomNavigation showLabels value={mobileSheetOpen ? 0 : -1}>
              <BottomNavigationAction
                label="Edit Tools"
                icon={<TuneOutlinedIcon />}
                data-testid="img-mobile-tools-btn"
                onClick={() => setMobileSheetOpen(true)}
                sx={{ minHeight: 52 }}
              />
              <BottomNavigationAction
                label="Download"
                icon={<DownloadOutlinedIcon />}
                data-testid="img-mobile-download-btn"
                onClick={() => void handleExportImage('png', 92)}
                sx={{ minHeight: 52 }}
              />
              <BottomNavigationAction
                label="To PDF"
                icon={<PictureAsPdfOutlinedIcon />}
                onClick={() => void handleSendToPdfEditor()}
                sx={{ minHeight: 52 }}
              />
            </BottomNavigation>
          </Paper>

          <Drawer
            anchor="bottom"
            open={mobileSheetOpen}
            onClose={() => setMobileSheetOpen(false)}
            PaperProps={{
              sx: { height: '78vh', borderTopLeftRadius: 16, borderTopRightRadius: 16 },
            }}
          >
            <ImageControlsPanel
              image={currentImage}
              ocrBoxes={ocrBoxes}
              onSetOcrBoxes={setOcrBoxes}
              selectedOcrBox={selectedOcrBox}
              onSelectOcrBox={setSelectedOcrBox}
              layers={layers}
              selectedLayer={selectedLayer}
              onAddLayer={(layer) => {
                setLayers((prev) => [...prev, layer]);
                setSelectedLayerId(layer.id);
              }}
              onUpdateLayer={(id, patch) =>
                setLayers((prev) => prev.map((l) => (l.id === id ? { ...l, ...patch } : l)))
              }
              onDeleteLayer={(id) => {
                setLayers((prev) => prev.filter((l) => l.id !== id));
                if (selectedLayerId === id) setSelectedLayerId(null);
              }}
              onApplyLayers={handleApplyLayers}
              cropMode={cropMode}
              onSetCropMode={setCropMode}
              cropBox={cropBox}
              regionMode={regionMode}
              onSetRegionMode={setRegionMode}
              regionBox={regionBox}
              onPushImageVersion={pushImageVersion}
              onExportImage={handleExportImage}
              onSendToPdfEditor={handleSendToPdfEditor}
              onBusyChange={setBusyMessage}
            />
          </Drawer>
        </>
      )}

      <FooterNotice />

      <Backdrop open={Boolean(busyMessage)} sx={{ zIndex: (t) => t.zIndex.modal + 10, color: '#fff' }}>
        <Stack alignItems="center" spacing={1.5}>
          <CircularProgress color="inherit" />
          <Typography variant="body2" fontWeight={600}>
            {busyMessage}
          </Typography>
        </Stack>
      </Backdrop>
    </Box>
  );
}
