import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import Header from './components/Header';
import AnnotationCanvas from './components/AnnotationCanvas';
import Controls from './components/Controls';
import ControlPanel from './components/ControlPanel';
import ImageMap from './components/ImageMap';
import { fetchImageBatch, fetchLabeledBatch, fetchImage, saveAnnotations, downloadAnnotations, triggerTraining, getTrainingStatus, triggerInference, getInferenceStatus, peekNextBatch, undoPredictions, redoPredictions, exportCOCO, fetchAllImagesStatus, fetchBatchAtOffset } from './services/api';
import type { ImageAnnotation, BoundingBox } from './types';
import { BATCH_SIZE, PREDEFINED_COLOR_NAMES } from './constants';

const Loader: React.FC<{ message: string }> = ({ message }) => (
  <div className="fixed inset-0 bg-gray-900/80 backdrop-blur-sm flex flex-col items-center justify-center z-50">
    <div className="w-16 h-16 border-4 border-dashed rounded-full animate-spin border-cyan-400"></div>
    <p className="mt-4 text-xl text-white font-semibold">{message}</p>
  </div>
);

export type AnnotationVisibility = 'all' | 'boxes' | 'none';
export type AppMode = 'label' | 'review';

function App() {
  const [annotations, setAnnotations] = useState<ImageAnnotation[]>([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [labelerName, setLabelerName] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [loadingMessage, setLoadingMessage] = useState('Fetching image batch...');
  const [statusMessage, setStatusMessage] = useState<{ type: 'success' | 'error', text: string } | null>(null);

  // State for batch size control
  const [batchSizeInput, setBatchSizeInput] = useState(BATCH_SIZE); // For the input field
  const [currentBatchSize, setCurrentBatchSize] = useState(0); // For the currently loaded batch

  const [totalLabeledCount, setTotalLabeledCount] = useState(0);

  const [labels, setLabels] = useState<string[]>([]);
  const [labelColors, setLabelColors] = useState<{ [key: string]: string }>({});

  const [noMoreImages, setNoMoreImages] = useState(false);
  const [annotationVisibility, setAnnotationVisibility] = useState<AnnotationVisibility>('all');
  const [trainingStatus, setTrainingStatus] = useState<'idle' | 'running' | 'completed' | 'failed'>('idle');
  const trainingPollRef = useRef<number | null>(null);
  const [inferenceStatus, setInferenceStatus] = useState<'idle' | 'running' | 'completed' | 'failed'>('idle');
  const inferencePollRef = useRef<number | null>(null);
  const [canUndoPredictions, setCanUndoPredictions] = useState(false);
  const [canRedoPredictions, setCanRedoPredictions] = useState(false);

  // Mode: 'label' for new images, 'review' for re-annotating labeled images
  const [appMode, setAppMode] = useState<AppMode>('label');
  const [reviewOffset, setReviewOffset] = useState(0);

  // Configurable training threshold
  const [minAnnotationsToTrain, setMinAnnotationsToTrain] = useState(200);

  // COCO export state
  const [isExporting, setIsExporting] = useState(false);

  const [mapOffset, setMapOffset] = useState(0); // current batch offset in sorted global image list
  const [allImagesStatus, setAllImagesStatus] = useState<{ id: string; annotated: boolean }[]>([]);
  const [showImageMap, setShowImageMap] = useState(false);
  const totalImagesRef = useRef(0); // total number of images in dataset

  const isReloadingRef = useRef(false);
  const appModeRef = useRef<AppMode>('label');
  useEffect(() => { appModeRef.current = appMode; }, [appMode]);
  // Always-current snapshot of annotations for use inside async callbacks/intervals
  const annotationsRef = useRef<ImageAnnotation[]>([]);
  useEffect(() => { annotationsRef.current = annotations; }, [annotations]);

  useEffect(() => {
    const newColors: { [key: string]: string } = {};
    const availableColors = [...PREDEFINED_COLOR_NAMES];
    
    labels.forEach(label => {
      newColors[label] = availableColors.shift() || 'gray';
    });

    setLabelColors(newColors);
  }, [labels]);
  
  const handleUpdateBoxLabel = useCallback((boxId: number, newLabel: string) => {
    setAnnotations(prev =>
      prev.map((anno, index) => {
        if (index !== currentIndex) return anno;
        return {
          ...anno,
          boxes: anno.boxes.map(box =>
            box.id === boxId ? { ...box, label: newLabel } : box
          ),
        };
      })
    );
  }, [currentIndex]);

  const loadNewBatch = useCallback(async (size: number, name: string, mode: AppMode = 'label', offset: number = 0): Promise<ImageAnnotation[]> => {
    isReloadingRef.current = true; // Set guard flag at the very start
    setIsLoading(true);
    setLoadingMessage(mode === 'review' ? 'Fetching labeled images for review...' : 'Fetching new image batch...');
    try {
      const { annotations: newImages, labels: newLabels, totalLabeledCount: newTotalCount } =
        mode === 'review'
          ? await fetchLabeledBatch(size, name, offset)
          : await fetchImageBatch(size, name);

      if (newImages.length === 0) {
        setAnnotations([]);
        setLabels(newLabels);
        setTotalLabeledCount(newTotalCount);
        setCurrentBatchSize(0);
        setNoMoreImages(true);
        setStatusMessage({ type: 'success', text: mode === 'review' ? 'No more images to review!' : 'No more images to label!' });
        setCurrentIndex(0);
        return [];
      }

      setLabels(newLabels);
      setAnnotations(newImages);
      setTotalLabeledCount(newTotalCount);
      setCurrentBatchSize(newImages.length);
      setNoMoreImages(false);
      setCurrentIndex(0);

      setStatusMessage({ type: 'success', text: mode === 'review' ? 'Labeled batch loaded for review!' : 'New batch loaded!' });
      return newImages;
    } catch (error) {
      console.error("Failed to fetch image batch:", error);
      setStatusMessage({ type: 'error', text: 'Failed to load images.' });
      return [];
    } finally {
      setIsLoading(false);
      // Defer resetting the flag until after the current render cycle has completed.
      setTimeout(() => {
        isReloadingRef.current = false;
      }, 0);
    }
  }, []);

  const loadBatchAtOffset = useCallback(async (offset: number, targetIndex: number = 0) => {
    if (!labelerName.trim()) return;
    const clampedOffset = Math.max(0, offset);
    setMapOffset(clampedOffset);
    setIsLoading(true);
    setLoadingMessage('Loading batch...');
    try {
      const { annotations: newImages, labels: newLabels, totalLabeledCount: newTotalCount } =
        await fetchBatchAtOffset(labelerName, batchSizeInput, clampedOffset);
      if (newImages.length === 0) {
        setNoMoreImages(true);
        setStatusMessage({ type: 'success', text: 'No images at this offset.' });
        return;
      }
      setAnnotations(newImages);
      setLabels(newLabels);
      setTotalLabeledCount(newTotalCount);
      setCurrentBatchSize(newImages.length);
      setNoMoreImages(false);
      setCurrentIndex(Math.min(targetIndex, newImages.length - 1));
      setStatusMessage({ type: 'success', text: 'Batch loaded!' });
    } catch (error) {
      setStatusMessage({ type: 'error', text: 'Failed to load batch.' });
    } finally {
      setIsLoading(false);
    }
  }, [labelerName, batchSizeInput]);

  const handlePrevBatch = useCallback(() => {
    loadBatchAtOffset(mapOffset - batchSizeInput);
  }, [mapOffset, batchSizeInput, loadBatchAtOffset]);

  const handleNextBatch = useCallback(() => {
    loadBatchAtOffset(mapOffset + batchSizeInput);
  }, [mapOffset, batchSizeInput, loadBatchAtOffset]);

  const handleMapCellClick = useCallback((batchIndex: number, imageIndex: number) => {
    const offset = batchIndex * batchSizeInput;
    loadBatchAtOffset(offset, imageIndex);
    setShowImageMap(false);
  }, [batchSizeInput, loadBatchAtOffset]);

  const handleOpenImageMap = useCallback(async () => {
    if (!labelerName.trim()) {
      setStatusMessage({ type: 'error', text: 'Enter a labeler name first.' });
      return;
    }
    const { images, total } = await fetchAllImagesStatus(labelerName);
    totalImagesRef.current = total;
    setAllImagesStatus(images);
    setShowImageMap(true);
  }, [labelerName]);

  const handleLoadBatch = useCallback(() => {
    if (!labelerName.trim()) {
      setStatusMessage({ type: 'error', text: 'Please enter a labeler name first.' });
      return;
    }
    setNoMoreImages(false); // Reset on new load attempt
    if (appMode === 'review') {
      setReviewOffset(0); // Reset to first page when manually loading
      loadNewBatch(batchSizeInput, labelerName, 'review', 0);
    } else {
      loadNewBatch(batchSizeInput, labelerName, 'label');
    }
  }, [loadNewBatch, batchSizeInput, labelerName, appMode]);

  const handleSetAppMode = useCallback((mode: AppMode) => {
    setAppMode(mode);
    setReviewOffset(0);
    // Clear current batch when switching modes
    setAnnotations([]);
    setCurrentBatchSize(0);
    setCurrentIndex(0);
    setNoMoreImages(false);
  }, []);

  useEffect(() => {
    if (statusMessage) {
      const timer = setTimeout(() => setStatusMessage(null), 3000);
      return () => clearTimeout(timer);
    }
  }, [statusMessage]);

  const handlePrev = useCallback(() => {
    setCurrentIndex((prev) => (prev > 0 ? prev - 1 : prev));
  }, []);

  const handleNext = useCallback(() => {
    setCurrentIndex((prev) => (prev < currentBatchSize - 1 ? prev + 1 : prev));
  }, [currentBatchSize]);
  
  const handleJumpToIndex = useCallback((index: number) => {
    if (index >= 0 && index < currentBatchSize) {
      setCurrentIndex(index);
    }
  }, [currentBatchSize]);

  const startTrainingAndPoll = useCallback((onComplete?: () => void) => {
    triggerTraining({ labelerName }).then(trainResult => {
      if (trainResult.success) {
        setTrainingStatus('running');
        const pollId = window.setInterval(async () => {
          const s = await getTrainingStatus();
          if (s.status === 'completed') {
            setTrainingStatus('completed');
            window.clearInterval(pollId);
            trainingPollRef.current = null;
            setStatusMessage({ type: 'success', text: 'Training complete! You can now run Predict.' });
            onComplete?.();
          } else if (s.status === 'failed') {
            setTrainingStatus('failed');
            setStatusMessage({ type: 'error', text: `Training failed: ${s.message}` });
            window.clearInterval(pollId);
            trainingPollRef.current = null;
          }
        }, 10000);
        trainingPollRef.current = pollId;
      } else {
        setStatusMessage({ type: 'error', text: trainResult.message });
      }
    });
  }, [labelerName]);

  const startInferenceAndPoll = useCallback((predictIds: string[] | undefined, onComplete?: () => void) => {
    triggerInference({ labelerName, predictIds }).then(result => {
      if (result.success) {
        setInferenceStatus('running');
        const pollId = window.setInterval(async () => {
          const s = await getInferenceStatus();
          setCanUndoPredictions(s.can_undo);
          setCanRedoPredictions(s.can_redo);
          if (s.status === 'completed') {
            setInferenceStatus('completed');
            window.clearInterval(pollId);
            inferencePollRef.current = null;
            // Refresh any image in the current batch that has no boxes —
            // works in both label and review mode. With the updated transformPayload
            // logic, predictions now fill in even for previously-cleared images.
            const snapshot = annotationsRef.current;
            const refreshed = await Promise.all(
              snapshot.map(async (anno) => {
                if (anno.boxes.length > 0) return anno;
                const updated = await fetchImage(anno.id, labelerName);
                return updated ?? anno;
              })
            );
            setAnnotations(refreshed);
            setStatusMessage({ type: 'success', text: 'Predictions ready!' });
            onComplete?.();
          } else if (s.status === 'failed') {
            setInferenceStatus('failed');
            setStatusMessage({ type: 'error', text: `Inference failed: ${s.message}` });
            window.clearInterval(pollId);
            inferencePollRef.current = null;
          }
        }, 10000);
        inferencePollRef.current = pollId;
      } else {
        setStatusMessage({ type: 'error', text: result.message });
      }
    });
  }, [labelerName]);

  const handleSaveBatch = useCallback(async () => {
    if (!labelerName.trim()) {
      setStatusMessage({ type: 'error', text: 'Please enter a labeler name before saving.' });
      return;
    }

    setIsLoading(true);
    setLoadingMessage('Saving annotations...');
    try {
      const result = await saveAnnotations({ labelerName, annotations });
      if (!result.success) throw new Error('API returned failure');

      setStatusMessage({ type: 'success', text: 'Batch saved! Loading next batch...' });

      if (appMode === 'review') {
        const nextOffset = reviewOffset + batchSizeInput;
        setReviewOffset(nextOffset);
        await loadNewBatch(batchSizeInput, labelerName, 'review', nextOffset);
      } else {
        await loadNewBatch(batchSizeInput, labelerName, 'label');
      }
    } catch (error) {
      console.error("Failed to save annotations:", error);
      setStatusMessage({ type: 'error', text: 'Failed to save. Please try again.' });
      setIsLoading(false);
    }
  }, [labelerName, annotations, loadNewBatch, batchSizeInput, appMode, reviewOffset]);

  const handleDownloadBatch = useCallback(async () => {
    if (!labelerName.trim()) {
      setStatusMessage({ type: 'error', text: 'Please enter a labeler name first.' });
      return;
    }

    setIsLoading(true);
    setLoadingMessage('Preparing download...');
    try {
      const result = await downloadAnnotations({ labelerName });
      if (result.success) {
        setStatusMessage({ type: 'success', text: 'Download ready! Check console for details.' });
      } else {
        throw new Error('API returned failure');
      }
    } catch (error) {
      console.error("Failed to prepare download:", error);
      setStatusMessage({ type: 'error', text: 'Failed to prepare download. Please try again.' });
    } finally {
      setIsLoading(false);
    }
  }, [labelerName]);

  const handleTriggerTraining = useCallback(() => {
    if (!labelerName.trim()) {
      setStatusMessage({ type: 'error', text: 'Please enter a labeler name first.' });
      return;
    }
    if (trainingStatus === 'running') {
      setStatusMessage({ type: 'error', text: 'Training is already in progress.' });
      return;
    }
    setStatusMessage({ type: 'success', text: 'Training started!' });
    startTrainingAndPoll();
  }, [labelerName, trainingStatus, startTrainingAndPoll]);

  const handlePredictNextBatch = useCallback(async () => {
    if (!labelerName.trim()) {
      setStatusMessage({ type: 'error', text: 'Please enter a labeler name first.' });
      return;
    }
    if (inferenceStatus === 'running') {
      setStatusMessage({ type: 'error', text: 'Inference is already in progress.' });
      return;
    }

    // Collect current batch unannotated IDs
    const currentUnannotated = annotations
      .filter(a => a.boxes.length === 0 && !a.hadLabelerAnnotation)
      .map(a => a.id);

    // Peek at next batch IDs (deterministic sorted order)
    const { image_ids: nextIds } = await peekNextBatch({ labelerName, batchSize: batchSizeInput });

    const predictIds = [...new Set([...currentUnannotated, ...nextIds])];

    if (predictIds.length === 0) {
      setStatusMessage({ type: 'success', text: 'No unannotated images to predict.' });
      return;
    }

    setStatusMessage({ type: 'success', text: `Predicting ${predictIds.length} images...` });
    startInferenceAndPoll(predictIds);
  }, [labelerName, inferenceStatus, annotations, batchSizeInput, startInferenceAndPoll]);

  const handlePredictAll = useCallback(() => {
    if (!labelerName.trim()) {
      setStatusMessage({ type: 'error', text: 'Please enter a labeler name first.' });
      return;
    }
    if (inferenceStatus === 'running') {
      setStatusMessage({ type: 'error', text: 'Inference is already in progress.' });
      return;
    }
    setStatusMessage({ type: 'success', text: 'Predicting all remaining images...' });
    // predictIds=undefined → predict_ids=[] → all remaining unlabeled
    startInferenceAndPoll(undefined);
  }, [labelerName, inferenceStatus, startInferenceAndPoll]);

  const handleUndoPredictions = useCallback(async () => {
    const result = await undoPredictions();
    setCanUndoPredictions(result.can_undo);
    setCanRedoPredictions(result.can_redo);
    if (result.success) {
      setStatusMessage({ type: 'success', text: result.message });
      // Refresh current batch: cleared predictions should disappear
      const snapshot = annotationsRef.current;
      const refreshed = await Promise.all(
        snapshot.map(async (anno) => {
          if (result.deleted_ids?.includes(anno.id)) {
            const updated = await fetchImage(anno.id, labelerName);
            return updated ?? anno;
          }
          return anno;
        })
      );
      setAnnotations(refreshed);
    } else {
      setStatusMessage({ type: 'error', text: result.message });
    }
  }, [labelerName]);

  const handleRedoPredictions = useCallback(async () => {
    const result = await redoPredictions();
    setCanUndoPredictions(result.can_undo);
    setCanRedoPredictions(result.can_redo);
    if (result.success) {
      setStatusMessage({ type: 'success', text: result.message });
      // Refresh current batch: restored predictions should appear
      const snapshot = annotationsRef.current;
      const refreshed = await Promise.all(
        snapshot.map(async (anno) => {
          if (result.restored_ids?.includes(anno.id)) {
            const updated = await fetchImage(anno.id, labelerName);
            return updated ?? anno;
          }
          return anno;
        })
      );
      setAnnotations(refreshed);
    } else {
      setStatusMessage({ type: 'error', text: result.message });
    }
  }, [labelerName]);

  // Cleanup polling on unmount
  useEffect(() => {
    return () => {
      if (trainingPollRef.current) window.clearInterval(trainingPollRef.current);
      if (inferencePollRef.current) window.clearInterval(inferencePollRef.current);
    };
  }, []);

  const handleExportCOCO = useCallback(async () => {
    if (!labelerName.trim()) {
      setStatusMessage({ type: 'error', text: 'Please enter a labeler name first.' });
      return;
    }
    setIsExporting(true);
    try {
      const result = await exportCOCO({ labelerName });
      if (result.success) {
        setStatusMessage({ type: 'success', text: `COCO export saved to: ${result.output_path}` });
      } else {
        setStatusMessage({ type: 'error', text: result.message || 'Export failed.' });
      }
    } catch (error) {
      setStatusMessage({ type: 'error', text: 'Export failed. Please try again.' });
    } finally {
      setIsExporting(false);
    }
  }, [labelerName]);

  // Fast Travel Logic
  const fastTravelTimeoutRef = useRef<number | null>(null);
  const fastTravelIntervalRef = useRef<number | null>(null);

  const handleJump = useCallback((direction: 'next' | 'prev') => {
      const jump = direction === 'next' ? 10 : -10;
      setCurrentIndex(prev => Math.max(0, Math.min(prev + jump, currentBatchSize - 1)));
  }, [currentBatchSize]);

  const stopFastTravel = useCallback(() => {
      if (fastTravelTimeoutRef.current) {
          clearTimeout(fastTravelTimeoutRef.current);
          fastTravelTimeoutRef.current = null;
      }
      if (fastTravelIntervalRef.current) {
          clearInterval(fastTravelIntervalRef.current);
          fastTravelIntervalRef.current = null;
      }
  }, []);

  // Effect for Navigation keys (Q & E) - uses stable dependencies
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (document.activeElement?.tagName.toLowerCase() === 'input' || e.repeat) {
        return;
      }

      const key = e.key.toLowerCase();
      if (key !== 'q' && key !== 'e') return;

      if (fastTravelTimeoutRef.current || fastTravelIntervalRef.current) {
        return;
      }

      const direction = key === 'e' ? 'next' : 'prev';
      
      fastTravelTimeoutRef.current = window.setTimeout(() => {
        handleJump(direction); 
        
        fastTravelIntervalRef.current = window.setInterval(() => {
          handleJump(direction);
        }, 200);
        
        fastTravelTimeoutRef.current = null;
      }, 500);
    };

    const handleKeyUp = (e: KeyboardEvent) => {
      if (document.activeElement?.tagName.toLowerCase() === 'input') {
        return;
      }

      const key = e.key.toLowerCase();
      if (key !== 'q' && key !== 'e') return;

      // If timeout is still set, it was a "short press"
      if (fastTravelTimeoutRef.current) {
        if (key === 'q') handlePrev();
        if (key === 'e') handleNext();
      }

      stopFastTravel();
    };



    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('keyup', handleKeyUp);
    window.addEventListener('blur', stopFastTravel);

    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('keyup', handleKeyUp);
      window.removeEventListener('blur', stopFastTravel);
      stopFastTravel(); // Cleanup on unmount
    };
  }, [handlePrev, handleNext, handleJump, stopFastTravel]);

  // Effect for Action keys (S & R) - can have unstable dependencies
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (document.activeElement?.tagName.toLowerCase() === 'input' || e.repeat) {
        return;
      }

      const key = e.key.toLowerCase();
      if (key === 's') {
        e.preventDefault();
        handleSaveBatch();
      } else if (key === 'r') {
        e.preventDefault();
        handleLoadBatch();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [handleSaveBatch, handleLoadBatch]);
  
  const handleUpdateBoxes = (boxes: BoundingBox[]) => {
    setAnnotations(prevAnnotations => 
      prevAnnotations.map((anno, index) => 
        index === currentIndex ? { ...anno, boxes } : anno
      )
    );
  };

  const handleToggleAnnotationVisibility = useCallback(() => {
    setAnnotationVisibility(prev => {
      if (prev === 'all') return 'boxes';
      if (prev === 'boxes') return 'none';
      return 'all'; // from 'none' back to 'all'
    });
  }, []);

  const currentAnnotation = useMemo(() => annotations[currentIndex], [annotations, currentIndex]);
  
  const reviewStatuses = useMemo(() => {
    return annotations.map((anno): 'has-annotations' | 'no-annotations' =>
      anno.boxes.length > 0 ? 'has-annotations' : 'no-annotations'
    );
  }, [annotations]);

  const canSave = useMemo(() => {
    return labelerName.trim().length > 0 && currentBatchSize > 0;
  }, [labelerName, currentBatchSize]);

  return (
    <div className="h-screen bg-gray-900 text-gray-100 flex p-2 font-sans gap-2">
      {isLoading && <Loader message={loadingMessage} />}
      
      {statusMessage && (
        <div className={`fixed top-5 right-5 px-6 py-3 rounded-lg shadow-lg z-[60] animate-pulse-once ${statusMessage.type === 'success' ? 'bg-green-600' : 'bg-red-600'} text-white`}>
          {statusMessage.text}
        </div>
      )}

      {showImageMap && (
        <ImageMap
          images={allImagesStatus}
          batchSize={batchSizeInput}
          currentOffset={mapOffset}
          onCellClick={handleMapCellClick}
          onClose={() => setShowImageMap(false)}
        />
      )}

      <ControlPanel
        labelerName={labelerName}
        setLabelerName={setLabelerName}
        batchSize={batchSizeInput}
        setBatchSize={setBatchSizeInput}
        onLoadBatch={handleLoadBatch}
        labels={labels}
        labelColors={labelColors}
        totalLabeledCount={totalLabeledCount}
        onDownloadBatch={handleDownloadBatch}
        annotationVisibility={annotationVisibility}
        onToggleAnnotationVisibility={handleToggleAnnotationVisibility}
        trainingStatus={trainingStatus}
        onTriggerTraining={handleTriggerTraining}
        inferenceStatus={inferenceStatus}
        onPredictNextBatch={handlePredictNextBatch}
        onPredictAll={handlePredictAll}
        canUndoPredictions={canUndoPredictions}
        canRedoPredictions={canRedoPredictions}
        onUndoPredictions={handleUndoPredictions}
        onRedoPredictions={handleRedoPredictions}
        appMode={appMode}
        onSetAppMode={handleSetAppMode}
        minAnnotationsToTrain={minAnnotationsToTrain}
        onSetMinAnnotationsToTrain={setMinAnnotationsToTrain}
        isExporting={isExporting}
        onExportCOCO={handleExportCOCO}
        onOpenImageMap={handleOpenImageMap}
      />
      
      <div className="flex-grow flex flex-col min-w-0 gap-2">
        <Header />
        
        <main className="flex-grow flex flex-col min-h-0">
          {currentAnnotation ? (
            <AnnotationCanvas
              key={currentAnnotation.id}
              annotation={currentAnnotation}
              onUpdateBoxes={handleUpdateBoxes}
              onUpdateBoxLabel={handleUpdateBoxLabel}
              labels={labels}
              labelColors={labelColors}
              visibility={annotationVisibility}
            />
          ) : (
            <div className="w-full h-full bg-gray-800 rounded-lg flex items-center justify-center text-center px-4">
              {isLoading ? (
                <p className="text-gray-400">Loading images...</p>
              ) : noMoreImages ? (
                <div className="text-center space-y-2">
                  <p className="text-gray-400">
                    {appMode === 'review' ? 'No more images to review!' : 'All images are already annotated — nothing new to label.'}
                  </p>
                  <p className="text-gray-500 text-sm">
                    Use <span className="text-cyan-400">Review mode</span> or the <span className="text-cyan-400">Image Map</span> button to navigate any batch.
                  </p>
                </div>
              ) : (
                <p className="text-gray-400">Please enter a Labeler Name and click 'Load' to begin.</p>
              )}
            </div>
          )}
        </main>

        <Controls
          currentIndex={currentIndex}
          batchSize={currentBatchSize}
          onPrev={handlePrev}
          onNext={handleNext}
          onSave={handleSaveBatch}
          canSave={canSave}
          reviewStatuses={reviewStatuses}
          onJumpTo={handleJumpToIndex}
          onPrevBatch={handlePrevBatch}
          onNextBatch={handleNextBatch}
          canPrevBatch={mapOffset > 0}
          canNextBatch={true}
        />
      </div>
    </div>
  );
}

export default App;