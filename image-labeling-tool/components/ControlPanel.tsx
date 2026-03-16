import React from 'react';
import { TAILWIND_COLORS, MAX_BATCH_SIZE } from '../constants';
import type { AppMode } from '../App';

interface ControlPanelProps {
  labelerName: string;
  setLabelerName: (name: string) => void;
  batchSize: number;
  setBatchSize: (size: number) => void;
  onLoadBatch: () => void;
  labels: string[];
  labelColors: { [key: string]: string };
  totalLabeledCount: number;
  onDownloadBatch: () => void;
  annotationVisibility: 'all' | 'boxes' | 'none';
  onToggleAnnotationVisibility: () => void;
  trainingStatus: 'idle' | 'running' | 'completed' | 'failed';
  onTriggerTraining: () => void;
  inferenceStatus: 'idle' | 'running' | 'completed' | 'failed';
  onPredictNextBatch: () => void;
  onPredictAll: () => void;
  canUndoPredictions: boolean;
  canRedoPredictions: boolean;
  onUndoPredictions: () => void;
  onRedoPredictions: () => void;
  appMode: AppMode;
  onSetAppMode: (mode: AppMode) => void;
  minAnnotationsToTrain: number;
  onSetMinAnnotationsToTrain: (value: number) => void;
  isExporting: boolean;
  onExportCOCO: () => void;
  onOpenImageMap: () => void;
}

const SpinnerIcon = () => (
  <svg className="animate-spin h-4 w-4" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
  </svg>
);

const ControlPanel: React.FC<ControlPanelProps> = ({
  labelerName,
  setLabelerName,
  batchSize,
  setBatchSize,
  onLoadBatch,
  labels,
  labelColors,
  totalLabeledCount,
  onDownloadBatch,
  annotationVisibility,
  onToggleAnnotationVisibility,
  trainingStatus,
  onTriggerTraining,
  inferenceStatus,
  onPredictNextBatch,
  onPredictAll,
  canUndoPredictions,
  canRedoPredictions,
  onUndoPredictions,
  onRedoPredictions,
  appMode,
  onSetAppMode,
  minAnnotationsToTrain,
  onSetMinAnnotationsToTrain,
  isExporting,
  onExportCOCO,
  onOpenImageMap,
}) => {
  const isTraining = trainingStatus === 'running';
  const isInferring = inferenceStatus === 'running';
  const noLabeler = labelerName.trim().length === 0;
  const notEnoughAnnotations = totalLabeledCount < minAnnotationsToTrain;

  return (
    <aside className="w-80 flex-shrink-0 bg-gray-800/50 rounded-xl shadow-lg p-6 flex flex-col gap-6 text-gray-300 overflow-y-auto">
      {/* Settings Section */}
      <div>
        <h2 className="text-xl font-bold text-cyan-400 mb-4 border-b border-gray-700 pb-2">Control Panel</h2>
        <div className="space-y-4">
          <div>
            <label htmlFor="labelerName" className="block text-sm font-medium mb-1">Labeler Name</label>
            <input
              id="labelerName"
              type="text"
              value={labelerName}
              onChange={(e) => setLabelerName(e.target.value)}
              placeholder="Enter your name"
              className="w-full bg-gray-700 text-white border border-gray-600 rounded-md px-3 py-1.5 focus:ring-2 focus:ring-cyan-500 focus:border-cyan-500 transition duration-200"
            />
          </div>

          {/* Mode Toggle */}
          <div>
            <label className="block text-sm font-medium mb-1">Mode</label>
            <div className="flex rounded-md overflow-hidden border border-gray-600">
              <button
                onClick={() => onSetAppMode('label')}
                className={`flex-1 px-3 py-1.5 text-sm font-semibold transition-colors ${
                  appMode === 'label'
                    ? 'bg-cyan-600 text-white'
                    : 'bg-gray-700 text-gray-400 hover:bg-gray-600'
                }`}
              >
                Label New
              </button>
              <button
                onClick={() => onSetAppMode('review')}
                className={`flex-1 px-3 py-1.5 text-sm font-semibold transition-colors ${
                  appMode === 'review'
                    ? 'bg-amber-600 text-white'
                    : 'bg-gray-700 text-gray-400 hover:bg-gray-600'
                }`}
              >
                Review
              </button>
            </div>
          </div>

          <div>
            <label htmlFor="batchSize" className="block text-sm font-medium mb-1">Images per Batch</label>
            <div className="flex items-center gap-2">
              <input
                id="batchSize"
                type="text"
                value={batchSize}
                onChange={(e) => setBatchSize(Math.min(MAX_BATCH_SIZE, Math.max(1, parseInt(e.target.value, 10) || 1)))}
                className="w-full bg-gray-700 text-white border border-gray-600 rounded-md px-3 py-1.5 focus:ring-2 focus:ring-cyan-500 focus:border-cyan-500 transition duration-200"
              />
              <button
                onClick={onLoadBatch}
                disabled={noLabeler}
                title={noLabeler ? "Enter a labeler name to load a batch" : "Load a new batch (R)"}
                className="flex items-center justify-center gap-2 px-4 py-1.5 bg-cyan-600 text-white rounded-md hover:bg-cyan-500 transition-colors font-semibold disabled:bg-gray-600 disabled:cursor-not-allowed"
              >
                <span>Load</span>
                <kbd className="px-1.5 py-0.5 text-xs font-sans font-semibold text-cyan-200 bg-black/20 border border-cyan-400/50 rounded">
                  R
                </kbd>
              </button>
            </div>
          </div>

          <button
            onClick={onOpenImageMap}
            disabled={noLabeler}
            title={noLabeler ? "Enter a labeler name first" : "Open image map — jump to any batch"}
            className="w-full flex items-center justify-center gap-2 px-4 py-1.5 bg-gray-700 text-gray-200 text-sm font-semibold rounded-md hover:bg-gray-600 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 20 20" fill="currentColor">
              <path fillRule="evenodd" d="M12 1.586l-4 4v12.828l4-4V1.586zM3.707 3.293A1 1 0 002 4v10a1 1 0 00.293.707L6 18.414V5.586L3.707 3.293zM17.707 5.293L14 1.586v12.828l2.293 2.293A1 1 0 0018 16V6a1 1 0 00-.293-.707z" clipRule="evenodd" />
            </svg>
            Image Map
          </button>
        </div>
      </div>

      {/* Stats */}
      <div className="flex justify-between items-center bg-gray-700/50 p-3 rounded-md">
        <span className="font-medium text-sm">Labeled Count:</span>
        <span className="font-mono text-lg font-bold text-cyan-300">{totalLabeledCount}</span>
      </div>

      {/* Training Section */}
      <div>
        <h3 className="text-base font-bold text-cyan-400 mb-2 border-b border-gray-700 pb-1">Training</h3>
        <div className="space-y-2">
          <div className="flex items-center gap-2">
            <label className="text-sm flex-shrink-0">Min. to train:</label>
            <input
              type="number"
              min={1}
              value={minAnnotationsToTrain}
              onChange={(e) => onSetMinAnnotationsToTrain(Math.max(1, parseInt(e.target.value, 10) || 1))}
              className="w-full bg-gray-700 text-white border border-gray-600 rounded-md px-3 py-1 text-sm focus:ring-2 focus:ring-cyan-500 focus:border-cyan-500"
            />
          </div>

          <button
            onClick={onTriggerTraining}
            disabled={noLabeler || isTraining || notEnoughAnnotations}
            title={
              noLabeler ? "Enter a labeler name first"
              : notEnoughAnnotations ? `Need at least ${minAnnotationsToTrain} annotated images`
              : isTraining ? "Training in progress..."
              : "Train model on all annotated data"
            }
            className={`w-full flex items-center justify-center gap-2 px-4 py-2 font-semibold rounded-lg shadow-md transition-colors duration-300 disabled:bg-gray-600 disabled:cursor-not-allowed ${
              isTraining ? 'bg-yellow-600 text-white cursor-wait'
              : trainingStatus === 'completed' ? 'bg-green-700 text-white hover:bg-green-600'
              : trainingStatus === 'failed' ? 'bg-red-700 text-white hover:bg-red-600'
              : 'bg-orange-600 text-white hover:bg-orange-500'
            }`}
          >
            {isTraining ? <><SpinnerIcon /><span>Training...</span></> : (
              <>
                <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 20 20" fill="currentColor">
                  <path d="M9 4.804A7.968 7.968 0 005.5 4c-1.255 0-2.443.29-3.5.804v10A7.969 7.969 0 015.5 14c1.669 0 3.218.51 4.5 1.385A7.962 7.962 0 0114.5 14c1.255 0 2.443.29 3.5.804v-10A7.968 7.968 0 0014.5 4c-1.255 0-2.443.29-3.5.804V12a1 1 0 11-2 0V4.804z" />
                </svg>
                <span>Train</span>
              </>
            )}
          </button>
          {notEnoughAnnotations && (
            <p className="text-xs text-gray-400 text-center">Need {minAnnotationsToTrain - totalLabeledCount} more annotations</p>
          )}
          {trainingStatus === 'completed' && <p className="text-xs text-green-400 text-center">Training complete!</p>}
          {trainingStatus === 'failed' && <p className="text-xs text-red-400 text-center">Training failed. Check server logs.</p>}
        </div>
      </div>

      {/* Inference Section */}
      <div>
        <h3 className="text-base font-bold text-cyan-400 mb-2 border-b border-gray-700 pb-1">Prediction</h3>
        <div className="space-y-2">
          <div className="flex gap-2">
            <button
              onClick={onPredictNextBatch}
              disabled={noLabeler || isInferring}
              title={noLabeler ? "Enter a labeler name first" : isInferring ? "Inference in progress..." : "Predict current unannotated + next batch"}
              className={`flex-1 flex items-center justify-center gap-1 px-3 py-2 font-semibold rounded-lg text-sm shadow-md transition-colors duration-300 disabled:bg-gray-600 disabled:cursor-not-allowed ${
                isInferring ? 'bg-yellow-600 text-white cursor-wait'
                : 'bg-violet-600 text-white hover:bg-violet-500'
              }`}
            >
              {isInferring ? <SpinnerIcon /> : (
                <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 20 20" fill="currentColor">
                  <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-8.707l-3-3a1 1 0 00-1.414 1.414L10.586 9H7a1 1 0 100 2h3.586l-1.293 1.293a1 1 0 101.414 1.414l3-3a1 1 0 000-1.414z" clipRule="evenodd" />
                </svg>
              )}
              <span>Predict Batch</span>
            </button>
            <button
              onClick={onPredictAll}
              disabled={noLabeler || isInferring}
              title={noLabeler ? "Enter a labeler name first" : isInferring ? "Inference in progress..." : "Predict all remaining unannotated images"}
              className={`flex-1 flex items-center justify-center gap-1 px-3 py-2 font-semibold rounded-lg text-sm shadow-md transition-colors duration-300 disabled:bg-gray-600 disabled:cursor-not-allowed ${
                isInferring ? 'bg-yellow-600 text-white cursor-wait'
                : 'bg-purple-600 text-white hover:bg-purple-500'
              }`}
            >
              {isInferring ? <SpinnerIcon /> : (
                <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 20 20" fill="currentColor">
                  <path d="M3 12v3c0 1.657 3.134 3 7 3s7-1.343 7-3v-3c0 1.657-3.134 3-7 3s-7-1.343-7-3z" />
                  <path d="M3 7v3c0 1.657 3.134 3 7 3s7-1.343 7-3V7c0 1.657-3.134 3-7 3S3 8.657 3 7z" />
                  <path d="M17 5c0 1.657-3.134 3-7 3S3 6.657 3 5s3.134-3 7-3 7 1.343 7 3z" />
                </svg>
              )}
              <span>Predict All</span>
            </button>
          </div>

          {isInferring && <p className="text-xs text-yellow-300 text-center">Inference running...</p>}
          {inferenceStatus === 'completed' && !isInferring && <p className="text-xs text-green-400 text-center">Predictions ready!</p>}
          {inferenceStatus === 'failed' && <p className="text-xs text-red-400 text-center">Inference failed. Check server logs.</p>}

          {/* Undo / Redo prediction buttons */}
          <div className="flex gap-2 pt-1">
            <button
              onClick={onUndoPredictions}
              disabled={!canUndoPredictions}
              title={canUndoPredictions ? "Undo last prediction operation (delete those prediction files)" : "Nothing to undo"}
              className="flex-1 flex items-center justify-center gap-1 px-3 py-1.5 text-sm font-semibold rounded-lg transition-colors disabled:bg-gray-700 disabled:text-gray-500 disabled:cursor-not-allowed bg-gray-600 text-white hover:bg-gray-500"
            >
              <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 20 20" fill="currentColor">
                <path fillRule="evenodd" d="M9.707 16.707a1 1 0 01-1.414 0l-6-6a1 1 0 010-1.414l6-6a1 1 0 011.414 1.414L5.414 9H17a1 1 0 110 2H5.414l4.293 4.293a1 1 0 010 1.414z" clipRule="evenodd" />
              </svg>
              Undo Predict
            </button>
            <button
              onClick={onRedoPredictions}
              disabled={!canRedoPredictions}
              title={canRedoPredictions ? "Redo prediction (restore deleted prediction files)" : "Nothing to redo"}
              className="flex-1 flex items-center justify-center gap-1 px-3 py-1.5 text-sm font-semibold rounded-lg transition-colors disabled:bg-gray-700 disabled:text-gray-500 disabled:cursor-not-allowed bg-gray-600 text-white hover:bg-gray-500"
            >
              <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 20 20" fill="currentColor">
                <path fillRule="evenodd" d="M10.293 3.293a1 1 0 011.414 0l6 6a1 1 0 010 1.414l-6 6a1 1 0 01-1.414-1.414L14.586 11H3a1 1 0 110-2h11.586l-4.293-4.293a1 1 0 010-1.414z" clipRule="evenodd" />
              </svg>
              Redo Predict
            </button>
          </div>
        </div>
      </div>

      {/* Export Section */}
      <div>
        <h3 className="text-base font-bold text-cyan-400 mb-2 border-b border-gray-700 pb-1">Export</h3>
        <button
          onClick={onExportCOCO}
          disabled={noLabeler || isExporting || totalLabeledCount === 0}
          title={
            noLabeler ? "Enter a labeler name first"
            : totalLabeledCount === 0 ? "No annotations to export yet"
            : "Export all annotations to COCO JSON format"
          }
          className="w-full flex items-center justify-center gap-2 px-4 py-2 bg-indigo-600 text-white font-semibold rounded-lg shadow-md hover:bg-indigo-500 transition-colors duration-300 disabled:bg-gray-600 disabled:cursor-not-allowed"
        >
          {isExporting ? (
            <><SpinnerIcon /><span>Exporting...</span></>
          ) : (
            <>
              <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 20 20" fill="currentColor">
                <path fillRule="evenodd" d="M3 17a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1zm3.293-7.707a1 1 0 011.414 0L9 10.586V3a1 1 0 112 0v7.586l1.293-1.293a1 1 0 111.414 1.414l-3 3a1 1 0 01-1.414 0l-3-3a1 1 0 010-1.414z" clipRule="evenodd" />
              </svg>
              <span>Export COCO</span>
            </>
          )}
        </button>
      </div>

      {/* Labels Section */}
      <div>
        <div className="flex justify-between items-center mb-3 border-b border-gray-700 pb-2">
          <h2 className="text-base font-bold text-cyan-400">Labels</h2>
          <button
            onClick={onToggleAnnotationVisibility}
            title={
              annotationVisibility === 'all' ? "Hide labels (show boxes only)" :
              annotationVisibility === 'boxes' ? "Hide all annotations" :
              "Show all annotations"
            }
            className="p-1 rounded-full hover:bg-gray-700 transition-colors"
            aria-label="Toggle annotation visibility"
          >
            {annotationVisibility === 'all' && (
              <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5" viewBox="0 0 20 20" fill="currentColor">
                <path d="M10 12a2 2 0 100-4 2 2 0 000 4z" />
                <path fillRule="evenodd" d="M.458 10C1.732 5.943 5.522 3 10 3s8.268 2.943 9.542 7c-1.274 4.057-5.02 7-9.542 7S1.732 14.057.458 10zM14 10a4 4 0 11-8 0 4 4 0 018 0z" clipRule="evenodd" />
              </svg>
            )}
            {annotationVisibility === 'boxes' && (
               <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M3 7v10a2 2 0 002 2h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2z" />
               </svg>
            )}
            {annotationVisibility === 'none' && (
              <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5 text-gray-500" viewBox="0 0 20 20" fill="currentColor">
                <path fillRule="evenodd" d="M3.707 2.293a1 1 0 00-1.414 1.414l14 14a1 1 0 001.414-1.414l-1.473-1.473A10.014 10.014 0 0019.542 10C18.268 5.943 14.478 3 10 3a9.958 9.958 0 00-4.512 1.074l-1.78-1.781zM10 12a2 2 0 100-4 2 2 0 000 4z" clipRule="evenodd" />
                <path d="M2 10s3.939 7 8 7a9.973 9.973 0 005.132-1.564l-1.428-1.428A7.96 7.96 0 0110 15c-3.517 0-6.443-2.613-7.5-6C3.003 7.98 4.144 6.742 5.48 5.865l-1.755-1.755A10.013 10.013 0 002 10z" />
              </svg>
            )}
          </button>
        </div>
        <div className="space-y-2 max-h-48 overflow-y-auto pr-2">
          {labels.length > 0 ? labels.map((label, index) => (
            <div key={label} className="flex items-center justify-between bg-gray-700/50 p-2 rounded-md h-10">
              <div className="flex items-center gap-3 truncate">
                <span
                  className="w-4 h-4 rounded-full border-2 border-gray-800 flex-shrink-0"
                  style={{ backgroundColor: TAILWIND_COLORS[labelColors[label]] || TAILWIND_COLORS['red'] }}
                ></span>
                <span className="truncate" title={label}>{label}</span>
              </div>
              <kbd className="text-xs font-mono bg-gray-900 px-1.5 py-0.5 rounded flex-shrink-0">{index + 1}</kbd>
            </div>
          )) : (
            <p className="text-sm text-gray-500 italic">No labels in this batch.</p>
          )}
        </div>
      </div>
    </aside>
  );
};

export default ControlPanel;
