export class CommandError extends Error {
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}
