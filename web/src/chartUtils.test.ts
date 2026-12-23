import { expect, test } from "bun:test";
import { hesseError } from "./chartUtils.ts";

test("the shown HESSE error comes from the covariance diagonal", () => {
  const covariance = [
    [4, 1, null],
    [1, 9, null],
    [null, null, null],
  ];
  expect(hesseError({ covariance }, 0)).toBe(2);
  expect(hesseError({ covariance }, 1)).toBe(3);
  expect(hesseError({ covariance }, 2)).toBeNull();
  expect(hesseError({ covariance: null }, 0)).toBeNull();
});
