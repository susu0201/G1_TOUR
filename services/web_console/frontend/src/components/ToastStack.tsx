import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';

export interface ToastItem {
  id: string;
  message: string;
  level: 'info' | 'success' | 'warn' | 'error';
}

interface ToastStackProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

export function ToastStack({ toasts, onDismiss }: ToastStackProps) {
  return (
    <div
      aria-live="polite"
      className="fixed bottom-20 lg:bottom-auto lg:top-[66px] right-4 lg:right-auto lg:left-1/2 lg:-translate-x-1/2 z-50 flex flex-col gap-2 max-w-sm pointer-events-none"
    >
      <AnimatePresence>
        {toasts.map((toast) => (
          <motion.div
            key={toast.id}
            initial={{ opacity: 0, y: 12, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.96 }}
            transition={{ duration: 0.16 }}
            className={`pointer-events-auto rounded-xl px-3.5 py-2.5 shadow-lg border backdrop-blur-md flex items-center gap-2.5 text-xs font-medium ${
              toast.level === 'error'
                ? 'bg-red-600/95 border-red-500 text-white'
                : toast.level === 'warn'
                  ? 'bg-amber-500/95 border-amber-400 text-slate-950'
                  : 'bg-slate-900/92 dark:bg-slate-800/95 border-slate-700 text-slate-100'
            }`}
          >
            {toast.level === 'error' ? (
              <AlertCircle className="w-4 h-4 shrink-0" />
            ) : toast.level === 'warn' ? (
              <Info className="w-4 h-4 shrink-0" />
            ) : toast.level === 'success' ? (
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
            ) : (
              <CheckCircle2 className="w-4 h-4 text-cyan-400 shrink-0" />
            )}
            <span className="flex-1 leading-snug">{toast.message}</span>
            <button
              type="button"
              onClick={() => onDismiss(toast.id)}
              aria-label="关闭通知"
              className="p-0.5 opacity-75 hover:opacity-100 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  );
}
