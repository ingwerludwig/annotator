import React from 'react';

type ReviewStatus = 'has-annotations' | 'no-annotations';

interface ControlsProps {
  currentIndex: number;
  batchSize: number;
  onPrev: () => void;
  onNext: () => void;
  onSave: () => void;
  canSave: boolean;
  reviewStatuses: ReviewStatus[];
  onJumpTo: (index: number) => void;
  onPrevBatch: () => void;
  onNextBatch: () => void;
  canPrevBatch: boolean;
  canNextBatch: boolean;
}

const Controls: React.FC<ControlsProps> = ({
  currentIndex, batchSize, onPrev, onNext, onSave, canSave,
  reviewStatuses, onJumpTo, onPrevBatch, onNextBatch, canPrevBatch, canNextBatch,
}) => {
  return (
    <div className="w-full p-2 flex items-center gap-2 bg-gray-800/50 rounded-xl shadow-lg">
      {/* Prev Batch */}
      <button
        onClick={onPrevBatch}
        disabled={!canPrevBatch}
        title="Previous batch"
        className="flex items-center gap-1 px-3 py-2 bg-gray-700 text-gray-300 text-sm font-semibold rounded-lg hover:bg-gray-600 transition disabled:opacity-40 disabled:cursor-not-allowed flex-shrink-0"
      >
        <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 20 20" fill="currentColor">
          <path fillRule="evenodd" d="M15.707 15.707a1 1 0 01-1.414 0l-5-5a1 1 0 010-1.414l5-5a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 010 1.414zm-6 0a1 1 0 01-1.414 0l-5-5a1 1 0 010-1.414l5-5a1 1 0 011.414 1.414L5.414 10l4.293 4.293a1 1 0 010 1.414z" clipRule="evenodd" />
        </svg>
        <span className="hidden sm:inline">Prev</span>
      </button>

      {/* Prev Image */}
      <button
        onClick={onPrev}
        title="Previous image (Q)"
        className="flex items-center gap-1.5 px-4 py-2 bg-gray-700 text-gray-200 font-semibold rounded-lg hover:bg-cyan-600 transition flex-shrink-0"
      >
        <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 20 20" fill="currentColor">
          <path fillRule="evenodd" d="M12.707 5.293a1 1 0 010 1.414L9.414 10l3.293 3.293a1 1 0 01-1.414 1.414l-4-4a1 1 0 010-1.414l4-4a1 1 0 011.414 0z" clipRule="evenodd" />
        </svg>
        <kbd className="px-1.5 py-0.5 text-xs font-sans text-cyan-200 bg-gray-900/50 border border-gray-600 rounded">Q</kbd>
      </button>

      {/* Progress bar + counter */}
      <div className="flex flex-col items-center flex-grow min-w-0">
        <span className="text-sm font-mono font-bold text-white mb-1.5">
          {batchSize > 0 ? `${currentIndex + 1} / ${batchSize}` : '- / -'}
        </span>
        <div className="w-full flex h-2.5 gap-1 cursor-pointer" title={batchSize > 0 ? "Click to jump to an image" : "No batch loaded"}>
          {reviewStatuses.map((status, index) => (
            <div
              key={index}
              onClick={() => onJumpTo(index)}
              className={`flex-1 h-full rounded-sm transition-all duration-300 ${
                status === 'has-annotations' ? 'bg-green-500' : 'bg-red-500'
              } ${index === currentIndex ? 'ring-2 ring-offset-2 ring-offset-gray-800/50 ring-white' : ''}`}
              title={`Image ${index + 1}: ${status === 'has-annotations' ? 'Has annotations' : 'No annotations'}`}
            />
          ))}
        </div>
      </div>

      {/* Next Image */}
      <button
        onClick={onNext}
        title="Next image (E)"
        className="flex items-center gap-1.5 px-4 py-2 bg-gray-700 text-gray-200 font-semibold rounded-lg hover:bg-cyan-600 transition flex-shrink-0"
      >
        <kbd className="px-1.5 py-0.5 text-xs font-sans text-cyan-200 bg-gray-900/50 border border-gray-600 rounded">E</kbd>
        <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 20 20" fill="currentColor">
          <path fillRule="evenodd" d="M7.293 14.707a1 1 0 010-1.414L10.586 10 7.293 6.707a1 1 0 011.414-1.414l4 4a1 1 0 010 1.414l-4 4a1 1 0 01-1.414 0z" clipRule="evenodd" />
        </svg>
      </button>

      {/* Next Batch */}
      <button
        onClick={onNextBatch}
        disabled={!canNextBatch}
        title="Next batch"
        className="flex items-center gap-1 px-3 py-2 bg-gray-700 text-gray-300 text-sm font-semibold rounded-lg hover:bg-gray-600 transition disabled:opacity-40 disabled:cursor-not-allowed flex-shrink-0"
      >
        <span className="hidden sm:inline">Next</span>
        <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4" viewBox="0 0 20 20" fill="currentColor">
          <path fillRule="evenodd" d="M10.293 15.707a1 1 0 010-1.414L14.586 10l-4.293-4.293a1 1 0 111.414-1.414l5 5a1 1 0 010 1.414l-5 5a1 1 0 01-1.414 0zm-6 0a1 1 0 010-1.414L8.586 10 4.293 5.707a1 1 0 011.414-1.414l5 5a1 1 0 010 1.414l-5 5a1 1 0 01-1.414 0z" clipRule="evenodd" />
        </svg>
      </button>

      {/* Save Batch */}
      <button
        onClick={onSave}
        disabled={!canSave}
        title="Save batch (S)"
        className="flex items-center gap-2 px-5 py-2 bg-green-600 text-white font-semibold rounded-lg hover:bg-green-500 transition disabled:bg-gray-600 disabled:cursor-not-allowed flex-shrink-0"
      >
        <span>Save</span>
        <kbd className="px-1.5 py-0.5 text-xs font-sans text-green-200 bg-black/20 border border-green-400/50 rounded">S</kbd>
      </button>
    </div>
  );
};

export default Controls;
