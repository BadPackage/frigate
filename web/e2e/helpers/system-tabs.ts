import type { FrigateApp } from "../fixtures/frigate-test";

export function systemTab(frigateApp: FrigateApp, name: string) {
  return frigateApp.page.getByRole("link", {
    name: new RegExp("^Select " + name + "$", "i"),
  });
}
