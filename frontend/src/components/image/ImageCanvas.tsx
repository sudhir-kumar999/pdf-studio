import { useEffect, useRef, useState } from 'react';
import { Box, Chip, IconButton, Paper, Stack, Tooltip, Typography } from '@mui/material';
import ZoomInIcon from '@mui/icons-material/ZoomIn';
import ZoomOutIcon from '@mui/icons-material/ZoomOut';
import FitScreenOutlinedIcon from '@mui/icons-material/FitScreenOutlined';
import type Konva from 'konva';
import {
  Arrow as KonvaArrow,
  Circle as KonvaCircle,
  Group as KonvaGroup,
  Image as KonvaImage,
  Layer as KonvaLayer,
  Line as KonvaLine,
  Rect as KonvaRect,
  RegularPolygon as KonvaPolygon,
  Stage as KonvaStage,
  Star as KonvaStar,
  Text as KonvaText,
  Transformer,
} from 'react-konva';
import { fetchImageBlobUrl } from '../../api/client';
import type { ImageCanvasLayer, ImageOcrBox, NormalizedRect } from '../../types';
import { resolvePreviewFontFamily, useAvailableFonts } from '../../utils/fonts';

interface ImageCanvasProps {
  imageId: string;
  originalImageId?: string | null;
  imageWidth: number;
  imageHeight: number;
  ocrBoxes: ImageOcrBox[];
  selectedOcrBoxId: string | null;
  onSelectOcrBox: (box: ImageOcrBox) => void;
  layers: ImageCanvasLayer[];
  selectedLayerId: string | null;
  onSelectLayer: (id: string | null) => void;
  onUpdateLayer: (id: string, patch: Partial<ImageCanvasLayer>) => void;
  cropMode: boolean;
  cropBox: NormalizedRect;
  onChangeCropBox: (box: NormalizedRect) => void;
  regionMode: boolean;
  regionBox: NormalizedRect;
  onChangeRegionBox: (box: NormalizedRect) => void;
}

function getTouchDistance(touches: TouchList): number {
  if (touches.length < 2) return 0;
  const dx = touches[0].clientX - touches[1].clientX;
  const dy = touches[0].clientY - touches[1].clientY;
  return Math.hypot(dx, dy);
}

export function ImageCanvas({
  imageId,
  originalImageId,
  imageWidth,
  imageHeight,
  ocrBoxes,
  selectedOcrBoxId,
  onSelectOcrBox,
  layers,
  selectedLayerId,
  onSelectLayer,
  onUpdateLayer,
  cropMode,
  cropBox,
  onChangeCropBox,
  regionMode,
  regionBox,
  onChangeRegionBox,
}: ImageCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Konva.Stage>(null);
  const trRef = useRef<Konva.Transformer>(null);
  const marqueeTrRef = useRef<Konva.Transformer>(null);
  const nodeRefs = useRef<Record<string, Konva.Node | null>>({});
  const marqueeRef = useRef<Konva.Rect | null>(null);
  const lastPinchDist = useRef<number | null>(null);

  const [stageSize, setStageSize] = useState({ width: 640, height: 480 });
  const [imgObj, setImgObj] = useState<HTMLImageElement | null>(null);
  const [zoom, setZoom] = useState(1);
  const [stagePos, setStagePos] = useState({ x: 0, y: 0 });
  const [showingOriginal, setShowingOriginal] = useState(false);
  const { fonts } = useAvailableFonts();

  // Compute responsive viewport size
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const updateSize = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setStageSize({ width: Math.floor(rect.width), height: Math.floor(rect.height) });
      }
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Load image blob securely via session cookies
  const displayImageId = showingOriginal && originalImageId ? originalImageId : imageId;
  useEffect(() => {
    let active = true;
    let objectUrl: string | null = null;
    fetchImageBlobUrl(displayImageId)
      .then((url) => {
        if (!active) {
          URL.revokeObjectURL(url);
          return;
        }
        objectUrl = url;
        const img = new window.Image();
        img.onload = () => {
          if (active) setImgObj(img);
        };
        img.src = url;
      })
      .catch(() => {
        if (active) setImgObj(null);
      });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [displayImageId]);

  const baseScale = Math.min(
    (stageSize.width - 28) / Math.max(1, imageWidth),
    (stageSize.height - 28) / Math.max(1, imageHeight),
    1.5,
  );
  const safeBaseScale = Number.isFinite(baseScale) && baseScale > 0.05 ? baseScale : 0.5;
  const drawW = imageWidth * safeBaseScale;
  const drawH = imageHeight * safeBaseScale;
  const originX = (stageSize.width - drawW) / 2;
  const originY = (stageSize.height - drawH) / 2;

  const fitZoom = () => {
    setZoom(1);
    setStagePos({ x: 0, y: 0 });
  };

  useEffect(() => {
    setZoom(1);
    setStagePos({ x: 0, y: 0 });
    setShowingOriginal(false);
  }, [imageId]);

  // Attach Transformer to selected Konva layer
  useEffect(() => {
    const tr = trRef.current;
    if (!tr) return;
    const node = selectedLayerId ? nodeRefs.current[selectedLayerId] : null;
    tr.nodes(node ? [node] : []);
    tr.getLayer()?.batchDraw();
  }, [selectedLayerId, layers]);

  // Attach Transformer to active Crop or Region Blur/Pixelate marquee
  useEffect(() => {
    const tr = marqueeTrRef.current;
    if (!tr) return;
    tr.nodes((cropMode || regionMode) && marqueeRef.current ? [marqueeRef.current] : []);
    tr.getLayer()?.batchDraw();
  }, [cropMode, regionMode, cropBox, regionBox]);

  const clampZoom = (next: number) => Math.min(4, Math.max(0.25, Number(next.toFixed(2))));

  return (
    <Box
      ref={containerRef}
      data-testid="image-canvas-container"
      sx={{
        position: 'relative',
        flex: 1,
        minHeight: 280,
        overflow: 'hidden',
        bgcolor: (theme) => (theme.palette.mode === 'dark' ? '#0b1120' : '#e2e8f0'),
        touchAction: 'none',
        userSelect: 'none',
      }}
    >
      {/* Floating Zoom & Pinch Controls */}
      <Paper
        elevation={2}
        sx={{
          position: 'absolute',
          top: 10,
          left: '50%',
          transform: 'translateX(-50%)',
          zIndex: 4,
          px: 1,
          py: 0.25,
          borderRadius: 99,
          display: 'flex',
          alignItems: 'center',
          gap: 0.5,
        }}
      >
        <Tooltip title="Zoom Out">
          <IconButton
            size="small"
            aria-label="Zoom out image"
            data-testid="img-zoom-out-btn"
            onClick={() => setZoom((z) => clampZoom(z - 0.2))}
            sx={{ minWidth: 36, minHeight: 36 }}
          >
            <ZoomOutIcon fontSize="small" />
          </IconButton>
        </Tooltip>
        <Typography variant="caption" fontWeight={700} sx={{ minWidth: 44, textAlign: 'center' }}>
          {Math.round(zoom * 100)}%
        </Typography>
        <Tooltip title="Zoom In">
          <IconButton
            size="small"
            aria-label="Zoom in image"
            data-testid="img-zoom-in-btn"
            onClick={() => setZoom((z) => clampZoom(z + 0.2))}
            sx={{ minWidth: 36, minHeight: 36 }}
          >
            <ZoomInIcon fontSize="small" />
          </IconButton>
        </Tooltip>
        <Tooltip title="Fit to Screen">
          <IconButton
            size="small"
            aria-label="Fit image to screen"
            data-testid="img-zoom-fit-btn"
            onClick={fitZoom}
            sx={{ minWidth: 36, minHeight: 36 }}
          >
            <FitScreenOutlinedIcon fontSize="small" />
          </IconButton>
        </Tooltip>
        <Chip
          size="small"
          label="100%"
          clickable
          variant="outlined"
          data-testid="img-zoom-100-btn"
          onClick={() => {
            const target = Math.max(0.25, Math.min(4, Number((1 / Math.max(0.05, safeBaseScale)).toFixed(2))));
            setZoom(target);
            setStagePos({ x: 0, y: 0 });
          }}
          sx={{ height: 26, fontSize: '0.7rem' }}
        />
        {originalImageId && originalImageId !== imageId && (
          <Chip
            size="small"
            label={showingOriginal ? 'Showing Original' : 'Compare Original'}
            clickable
            color={showingOriginal ? 'primary' : 'default'}
            variant={showingOriginal ? 'filled' : 'outlined'}
            data-testid="image-compare-original-toggle"
            onClick={() => setShowingOriginal((v) => !v)}
            sx={{ height: 26, fontSize: '0.7rem' }}
          />
        )}
      </Paper>

      <KonvaStage
        ref={stageRef}
        width={stageSize.width}
        height={stageSize.height}
        scaleX={zoom}
        scaleY={zoom}
        x={stagePos.x}
        y={stagePos.y}
        draggable={!selectedLayerId && !cropMode && !regionMode}
        onDragEnd={(e) => {
          if (e.target === stageRef.current) {
            setStagePos({ x: e.target.x(), y: e.target.y() });
          }
        }}
        onWheel={(e) => {
          e.evt.preventDefault();
          const delta = e.evt.deltaY < 0 ? 1.08 : 0.92;
          setZoom((z) => clampZoom(z * delta));
        }}
        onTouchMove={(e) => {
          const touches = e.evt.touches;
          if (touches && touches.length === 2) {
            e.evt.preventDefault();
            const dist = getTouchDistance(touches);
            if (lastPinchDist.current && lastPinchDist.current > 0) {
              const ratio = dist / lastPinchDist.current;
              setZoom((z) => clampZoom(z * ratio));
            }
            lastPinchDist.current = dist;
          }
        }}
        onTouchEnd={() => {
          lastPinchDist.current = null;
        }}
        onMouseDown={(e) => {
          if (e.target === e.target.getStage()) {
            onSelectLayer(null);
          }
        }}
      >
        <KonvaLayer>
          <KonvaGroup x={originX} y={originY}>
            {/* Checkerboard-backed photo surface */}
            <KonvaRect
              x={0}
              y={0}
              width={drawW}
              height={drawH}
              fill="#ffffff"
              shadowColor="rgba(0,0,0,0.22)"
              shadowBlur={14}
              listening={false}
            />
            {imgObj && (
              <KonvaImage
                image={imgObj}
                x={0}
                y={0}
                width={drawW}
                height={drawH}
                onMouseDown={() => onSelectLayer(null)}
                onTap={() => onSelectLayer(null)}
              />
            )}

            {/* Detected OCR Text Bounding Boxes */}
            {ocrBoxes.map((box) => {
              const isSelected = box.box_id === selectedOcrBoxId;
              return (
                <KonvaRect
                  key={box.box_id}
                  x={box.bbox.x * drawW}
                  y={box.bbox.y * drawH}
                  width={Math.max(8, box.bbox.width * drawW)}
                  height={Math.max(8, box.bbox.height * drawH)}
                  stroke={isSelected ? '#2563eb' : '#0ea5e9'}
                  strokeWidth={isSelected ? 2.5 : 1.5}
                  dash={isSelected ? undefined : [4, 3]}
                  fill={isSelected ? 'rgba(37, 99, 235, 0.16)' : 'rgba(14, 165, 233, 0.08)'}
                  onClick={(e) => {
                    e.cancelBubble = true;
                    onSelectOcrBox(box);
                  }}
                  onTap={(e) => {
                    e.cancelBubble = true;
                    onSelectOcrBox(box);
                  }}
                />
              );
            })}

            {/* Added Interactive Canvas Layers */}
            {layers.map((layer) => {
              const lx = layer.x * drawW;
              const ly = layer.y * drawH;
              const lw = Math.max(20, layer.width * drawW);
              const lh = Math.max(20, layer.height * drawH);
              const commonProps = {
                x: lx,
                y: ly,
                rotation: layer.rotation || 0,
                draggable: true,
                ref: (node: Konva.Node | null) => {
                  nodeRefs.current[layer.id] = node;
                },
                onClick: (e: Konva.KonvaEventObject<MouseEvent>) => {
                  e.cancelBubble = true;
                  onSelectLayer(layer.id);
                },
                onTap: (e: Konva.KonvaEventObject<Event>) => {
                  e.cancelBubble = true;
                  onSelectLayer(layer.id);
                },
                onDragEnd: (e: Konva.KonvaEventObject<DragEvent>) => {
                  onUpdateLayer(layer.id, {
                    x: Number((e.target.x() / drawW).toFixed(4)),
                    y: Number((e.target.y() / drawH).toFixed(4)),
                  });
                },
                onTransformEnd: (e: Konva.KonvaEventObject<Event>) => {
                  const node = e.target;
                  const sx = node.scaleX();
                  const sy = node.scaleY();
                  node.scaleX(1);
                  node.scaleY(1);
                  const nextW = Math.max(0.03, (lw * sx) / drawW);
                  const nextH = Math.max(0.03, (lh * sy) / drawH);
                  onUpdateLayer(layer.id, {
                    x: Number((node.x() / drawW).toFixed(4)),
                    y: Number((node.y() / drawH).toFixed(4)),
                    width: Number(nextW.toFixed(4)),
                    height: Number(nextH.toFixed(4)),
                    rotation: Math.round(node.rotation()),
                  });
                },
              };

              if (layer.kind === 'text') {
                const fontStyle = `${layer.bold ? 'bold ' : ''}${layer.italic ? 'italic' : ''}`.trim() || 'normal';
                const scaledSize = Math.max(10, (layer.font_size || 32) * safeBaseScale);
                return (
                  <KonvaText
                    key={layer.id}
                    {...commonProps}
                    width={lw}
                    text={layer.text || 'Text'}
                    fontSize={scaledSize}
                    fontFamily={resolvePreviewFontFamily(layer.font_id || 'noto-sans', fonts)}
                    fontStyle={fontStyle}
                    fill={layer.color || '#111827'}
                    stroke={layer.outline_width && layer.outline_width > 0 ? layer.outline_color || '#ffffff' : undefined}
                    strokeWidth={layer.outline_width ? layer.outline_width * safeBaseScale : 0}
                    shadowEnabled={Boolean(layer.shadow)}
                    shadowColor="rgba(0,0,0,0.55)"
                    shadowBlur={4}
                    shadowOffsetX={2}
                    shadowOffsetY={2}
                  />
                );
              }
              if (layer.kind === 'rect') {
                return (
                  <KonvaRect
                    key={layer.id}
                    {...commonProps}
                    width={lw}
                    height={lh}
                    stroke={layer.color || '#ef4444'}
                    strokeWidth={layer.stroke_width || 4}
                    fill={layer.fill_color && layer.fill_color !== 'transparent' ? layer.fill_color : undefined}
                  />
                );
              }
              if (layer.kind === 'circle') {
                return (
                  <KonvaCircle
                    key={layer.id}
                    {...commonProps}
                    x={lx + lw / 2}
                    y={ly + lh / 2}
                    radius={Math.max(12, Math.min(lw, lh) / 2)}
                    stroke={layer.color || '#ef4444'}
                    strokeWidth={layer.stroke_width || 4}
                    fill={layer.fill_color && layer.fill_color !== 'transparent' ? layer.fill_color : undefined}
                    onDragEnd={(e) => {
                      onUpdateLayer(layer.id, {
                        x: Number(((e.target.x() - lw / 2) / drawW).toFixed(4)),
                        y: Number(((e.target.y() - lh / 2) / drawH).toFixed(4)),
                      });
                    }}
                  />
                );
              }
              if (layer.kind === 'line' || layer.kind === 'arrow') {
                const Comp = layer.kind === 'arrow' ? KonvaArrow : KonvaLine;
                return (
                  <Comp
                    key={layer.id}
                    {...commonProps}
                    points={[0, lh / 2, lw, lh / 2]}
                    stroke={layer.color || '#ef4444'}
                    fill={layer.color || '#ef4444'}
                    strokeWidth={layer.stroke_width || 4}
                    pointerLength={12}
                    pointerWidth={12}
                  />
                );
              }
              // Stickers
              const sId = layer.sticker_id || 'star';
              return (
                <KonvaGroup key={layer.id} {...commonProps} width={lw} height={lh}>
                  {sId === 'star' ? (
                    <KonvaStar
                      x={lw / 2}
                      y={lh / 2}
                      numPoints={5}
                      innerRadius={Math.min(lw, lh) * 0.22}
                      outerRadius={Math.min(lw, lh) * 0.48}
                      fill={layer.color || '#f59e0b'}
                      stroke="#ffffff"
                      strokeWidth={2}
                    />
                  ) : sId === 'warning' ? (
                    <KonvaPolygon
                      x={lw / 2}
                      y={lh / 2}
                      sides={3}
                      radius={Math.min(lw, lh) * 0.48}
                      fill={layer.color || '#eab308'}
                      stroke="#0f172a"
                      strokeWidth={2}
                    />
                  ) : (
                    <>
                      <KonvaRect
                        width={lw}
                        height={lh}
                        cornerRadius={10}
                        fill={layer.color || '#10b981'}
                        stroke="#ffffff"
                        strokeWidth={2}
                      />
                      <KonvaText
                        width={lw}
                        height={lh}
                        text={sId.toUpperCase()}
                        fill="#ffffff"
                        fontStyle="bold"
                        fontSize={Math.max(11, Math.min(lw, lh) * 0.34)}
                        align="center"
                        verticalAlign="middle"
                      />
                    </>
                  )}
                </KonvaGroup>
              );
            })}

            {/* Crop / Blur-Pixelate Region Marquee */}
            {(cropMode || regionMode) && (
              <KonvaRect
                ref={marqueeRef}
                x={(cropMode ? cropBox : regionBox).x * drawW}
                y={(cropMode ? cropBox : regionBox).y * drawH}
                width={Math.max(16, (cropMode ? cropBox : regionBox).width * drawW)}
                height={Math.max(16, (cropMode ? cropBox : regionBox).height * drawH)}
                stroke={cropMode ? '#16a34a' : '#f97316'}
                strokeWidth={2.5}
                dash={[6, 4]}
                fill={cropMode ? 'rgba(22, 163, 74, 0.12)' : 'rgba(249, 115, 22, 0.18)'}
                draggable
                onDragEnd={(e) => {
                  const active = cropMode ? cropBox : regionBox;
                  const nx = Math.max(0, Math.min(1 - active.width, e.target.x() / drawW));
                  const ny = Math.max(0, Math.min(1 - active.height, e.target.y() / drawH));
                  const setter = cropMode ? onChangeCropBox : onChangeRegionBox;
                  setter({ ...active, x: Number(nx.toFixed(4)), y: Number(ny.toFixed(4)) });
                }}
                onTransformEnd={(e) => {
                  const node = e.target;
                  const sx = node.scaleX();
                  const sy = node.scaleY();
                  node.scaleX(1);
                  node.scaleY(1);
                  const nx = Math.max(0, node.x() / drawW);
                  const ny = Math.max(0, node.y() / drawH);
                  const nw = Math.max(0.04, Math.min(1 - nx, (node.width() * sx) / drawW));
                  const nh = Math.max(0.04, Math.min(1 - ny, (node.height() * sy) / drawH));
                  const setter = cropMode ? onChangeCropBox : onChangeRegionBox;
                  setter({
                    x: Number(nx.toFixed(4)),
                    y: Number(ny.toFixed(4)),
                    width: Number(nw.toFixed(4)),
                    height: Number(nh.toFixed(4)),
                  });
                }}
              />
            )}

            <Transformer ref={trRef} rotateEnabled enabledAnchors={['top-left', 'top-right', 'bottom-left', 'bottom-right']} />
            <Transformer ref={marqueeTrRef} rotateEnabled={false} keepRatio={false} />
          </KonvaGroup>
        </KonvaLayer>
      </KonvaStage>

      <Stack
        direction="row"
        sx={{
          position: 'absolute',
          bottom: 10,
          left: 12,
          bgcolor: 'rgba(15, 23, 42, 0.72)',
          color: '#fff',
          px: 1.25,
          py: 0.4,
          borderRadius: 1.5,
          pointerEvents: 'none',
        }}
      >
        <Typography variant="caption">
          {imageWidth} × {imageHeight} px
        </Typography>
      </Stack>
    </Box>
  );
}
