import type {
  InputHTMLAttributes,
  ReactNode,
  SelectHTMLAttributes,
  TextareaHTMLAttributes,
} from "react";

interface FieldFrameProps {
  id: string;
  label: string;
  hint?: string;
  error?: string;
  required?: boolean;
  children: ReactNode;
}

function FieldFrame({
  id,
  label,
  hint,
  error,
  required,
  children,
}: FieldFrameProps) {
  const descriptionId = `${id}-description`;

  return (
    <div className="grid gap-1.5">
      <label htmlFor={id} className="text-body font-semibold text-ink">
        {label}
        {required ? <span aria-hidden="true" className="ml-1 text-failure">*</span> : null}
      </label>
      {children}
      {error || hint ? (
        <p
          id={descriptionId}
          className={error ? "text-label font-medium text-failure" : "text-label text-muted"}
        >
          {error ?? hint}
        </p>
      ) : null}
    </div>
  );
}

function fieldDescriptionId(id: string, hasDescription: boolean) {
  return hasDescription ? `${id}-description` : undefined;
}

export interface TextInputProps extends InputHTMLAttributes<HTMLInputElement> {
  id: string;
  label: string;
  hint?: string;
  error?: string;
}

export function TextInput({
  id,
  label,
  hint,
  error,
  required,
  className = "",
  ...props
}: TextInputProps) {
  return (
    <FieldFrame id={id} label={label} hint={hint} error={error} required={required}>
      <input
        {...props}
        id={id}
        required={required}
        aria-invalid={error ? true : undefined}
        aria-describedby={fieldDescriptionId(id, Boolean(error || hint))}
        className={`iiq-control w-full px-3 text-body placeholder:text-muted-subtle ${className}`}
      />
    </FieldFrame>
  );
}

export interface TextAreaProps extends TextareaHTMLAttributes<HTMLTextAreaElement> {
  id: string;
  label: string;
  hint?: string;
  error?: string;
}

export function TextArea({
  id,
  label,
  hint,
  error,
  required,
  className = "",
  ...props
}: TextAreaProps) {
  return (
    <FieldFrame id={id} label={label} hint={hint} error={error} required={required}>
      <textarea
        {...props}
        id={id}
        required={required}
        aria-invalid={error ? true : undefined}
        aria-describedby={fieldDescriptionId(id, Boolean(error || hint))}
        className={`iiq-control min-h-32 w-full resize-y px-3 py-2.5 text-body placeholder:text-muted-subtle ${className}`}
      />
    </FieldFrame>
  );
}

export interface SelectInputProps extends SelectHTMLAttributes<HTMLSelectElement> {
  id: string;
  label: string;
  hint?: string;
  error?: string;
  children: ReactNode;
}

export function SelectInput({
  id,
  label,
  hint,
  error,
  required,
  className = "",
  children,
  ...props
}: SelectInputProps) {
  return (
    <FieldFrame id={id} label={label} hint={hint} error={error} required={required}>
      <select
        {...props}
        id={id}
        required={required}
        aria-invalid={error ? true : undefined}
        aria-describedby={fieldDescriptionId(id, Boolean(error || hint))}
        className={`iiq-control w-full px-3 text-body ${className}`}
      >
        {children}
      </select>
    </FieldFrame>
  );
}
