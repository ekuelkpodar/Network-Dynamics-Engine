import type { ReactNode } from "react";
import { Button, Checkbox, Input, Label, ListBox, ListBoxItem, NumberField, Popover, Radio, RadioGroup, Select, SelectValue, Text } from "react-aria-components";
import { STATE_LABEL, type ModelState } from "../api";

export function StateBadge({ state }: { state: ModelState }) {
  const cls = state === "implemented-and-verified" ? "good" : state === "implemented-unverified" ? "warn" : state === "blocked" ? "bad" : "";
  const icon = state === "implemented-and-verified" ? "✓" : state === "implemented-unverified" ? "!" : state === "blocked" ? "⦸" : "–";
  return (
    <span className={`badge ${cls}`}>
      <span aria-hidden="true">{icon}</span>
      {STATE_LABEL[state]}
    </span>
  );
}

export interface Option {
  id: string;
  label: string;
  hint?: string;
}

export function Pick({ label, value, onChange, options, help, placeholder }: {
  label: string;
  value: string | null;
  onChange: (v: string) => void;
  options: Option[];
  help?: ReactNode;
  placeholder?: string;
}) {
  return (
    <Select className="field" selectedKey={value} onSelectionChange={(k) => k !== null && onChange(String(k))} placeholder={placeholder}>
      <Label>{label}</Label>
      <Button className="select-btn">
        <SelectValue>{({ isPlaceholder, selectedText, defaultChildren }) => (isPlaceholder ? defaultChildren : selectedText)}</SelectValue>
        <span aria-hidden="true">▾</span>
      </Button>
      {help && <Text slot="description" className="help">{help}</Text>}
      <Popover className="popover">
        <ListBox>
          {options.map((o) => (
            <ListBoxItem key={o.id} id={o.id} textValue={o.label}>
              {o.label}
              {o.hint && <small>{o.hint}</small>}
            </ListBoxItem>
          ))}
        </ListBox>
      </Popover>
    </Select>
  );
}

export function Num({ label, value, onChange, min, max, step, help, integer, required, placeholder }: {
  label: ReactNode;
  value: number | null;
  onChange: (v: number | null) => void;
  min?: number;
  max?: number;
  step?: number;
  help?: ReactNode;
  integer?: boolean;
  required?: boolean;
  placeholder?: string;
}) {
  return (
    <NumberField
      className="field"
      value={value ?? NaN}
      onChange={(v) => onChange(Number.isNaN(v) ? null : v)}
      minValue={min}
      maxValue={max}
      step={step}
      isRequired={required}
      isInvalid={required && value === null}
      formatOptions={integer ? { maximumFractionDigits: 0, useGrouping: false } : { maximumSignificantDigits: 8, useGrouping: false }}
    >
      <Label>{label}</Label>
      <Input placeholder={placeholder} />
      {help && <Text slot="description" className="help">{help}</Text>}
    </NumberField>
  );
}

export function Segmented({ label, value, onChange, options }: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  options: Option[];
}) {
  return (
    <RadioGroup className="field" value={value} onChange={onChange} orientation="horizontal">
      <Label>{label}</Label>
      <div className="segmented">
        {options.map((o) => (
          <Radio key={o.id} value={o.id}>{o.label}</Radio>
        ))}
      </div>
    </RadioGroup>
  );
}

export function Check({ checked, onChange, children }: { checked: boolean; onChange: (v: boolean) => void; children: ReactNode }) {
  return (
    <Checkbox className="check" isSelected={checked} onChange={onChange}>
      <span className="box" aria-hidden="true">{checked ? "✓" : ""}</span>
      {children}
    </Checkbox>
  );
}
